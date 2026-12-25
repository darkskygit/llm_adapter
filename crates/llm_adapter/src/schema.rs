use std::{
  cmp::Ordering,
  collections::{HashMap, HashSet},
};

use regex_lite::Regex;
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;

const MAX_REF_DEPTH: usize = 128;
const MIN_EVAL_STEPS: usize = 500_000;
const MAX_EVAL_STEPS: usize = 10_000_000;
const EVAL_STEPS_PER_NODE: usize = 256;
const MAX_MEMO_ENTRIES: usize = 1_000_000;

#[derive(Debug, Error)]
pub enum SchemaValidationError {
  #[error("Failed to compile JSON schema: {0}")]
  Compile(String),
  #[error("Structured output does not match JSON schema: {0}")]
  Validate(String),
}

pub fn validate_json_schema(schema: &Value, value: &Value) -> Result<(), SchemaValidationError> {
  let compiled = CompiledSchema::compile(schema).map_err(SchemaValidationError::Compile)?;
  compiled
    .validate(value)
    .map_err(|details| SchemaValidationError::Validate(details.join("; ")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decimal {
  neg: bool,
  coeff: u128,
  exp10: i32,
}

impl Decimal {
  fn from_u128(neg: bool, mut coeff: u128) -> Self {
    if coeff == 0 {
      return Self {
        neg: false,
        coeff: 0,
        exp10: 0,
      };
    }
    let mut exp10 = 0_i32;
    while coeff.is_multiple_of(10) {
      coeff /= 10;
      exp10 += 1;
    }
    Self { neg, coeff, exp10 }
  }

  fn from_number(number: &Number) -> Result<Self, String> {
    if let Some(u) = number.as_u64() {
      return Ok(Self::from_u128(false, u128::from(u)));
    }
    if let Some(i) = number.as_i64() {
      return Ok(Self::from_u128(i < 0, u128::from(i.unsigned_abs())));
    }
    // Exact integer-valued f64 below 2^64 (e.g. 2^63 = 9223372036854775808.0,
    // whose Ryu shortest decimal string rounds to 9223372036854776000.0).
    // Values >= 2^64 fall through to Ryu shortest decimal string parsing so
    // scientific notation such as 1e23 preserves exact decimal semantics.
    const TWO_POW_64: f64 = 18446744073709551616.0;
    if let Some(f) = number.as_f64()
      && f.is_finite()
      && f.fract() == 0.0
      && f.abs() < TWO_POW_64
    {
      return Ok(Self::from_u128(f.is_sign_negative(), f.abs() as u128));
    }

    let raw = number.to_string();
    let (neg, rest) = match raw.strip_prefix('-') {
      Some(stripped) => (true, stripped),
      None => (false, raw.as_str()),
    };
    let (mantissa, exp_part) = match rest.find(['e', 'E']) {
      Some(idx) => {
        let exp: i32 = rest[idx + 1..]
          .parse()
          .map_err(|_| format!("invalid exponent in number `{raw}`"))?;
        (&rest[..idx], exp)
      }
      None => (rest, 0),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
      Some((int_p, frac_p)) => (int_p, frac_p),
      None => (mantissa, ""),
    };
    let mut coeff: u128 = 0;
    for ch in int_part.chars().chain(frac_part.chars()) {
      let digit = ch
        .to_digit(10)
        .ok_or_else(|| format!("invalid digit in number `{raw}`"))?;
      coeff = coeff
        .checked_mul(10)
        .and_then(|v| v.checked_add(u128::from(digit)))
        .ok_or_else(|| format!("number `{raw}` exceeds exact decimal precision"))?;
    }
    if coeff == 0 {
      return Ok(Self {
        neg: false,
        coeff: 0,
        exp10: 0,
      });
    }
    let frac_len = i32::try_from(frac_part.len()).map_err(|_| format!("number `{raw}` fraction too long"))?;
    let mut exp10 = exp_part
      .checked_sub(frac_len)
      .ok_or_else(|| format!("exponent overflow in number `{raw}`"))?;
    while coeff.is_multiple_of(10) {
      coeff /= 10;
      exp10 = exp10
        .checked_add(1)
        .ok_or_else(|| format!("exponent overflow in number `{raw}`"))?;
    }
    Ok(Self { neg, coeff, exp10 })
  }

  fn is_integer(self) -> bool {
    self.coeff == 0 || self.exp10 >= 0
  }

  fn is_positive(self) -> bool {
    !self.neg && self.coeff > 0
  }

  fn format_canonical(self) -> String {
    if self.coeff == 0 {
      return "0".to_string();
    }
    if self.neg {
      format!("-{}e{}", self.coeff, self.exp10)
    } else {
      format!("{}e{}", self.coeff, self.exp10)
    }
  }

  fn cmp_abs(self, other: Self) -> Ordering {
    let d1 = i64::from(digits10(self.coeff));
    let d2 = i64::from(digits10(other.coeff));
    let msb1 = i64::from(self.exp10) + d1 - 1;
    let msb2 = i64::from(other.exp10) + d2 - 1;
    if msb1 != msb2 {
      return msb1.cmp(&msb2);
    }
    if self.exp10 > other.exp10 {
      let diff = u32::try_from(i64::from(self.exp10) - i64::from(other.exp10)).ok();
      match diff
        .and_then(|d| 10_u128.checked_pow(d))
        .and_then(|p| self.coeff.checked_mul(p))
      {
        Some(scaled) => scaled.cmp(&other.coeff),
        None => Ordering::Greater,
      }
    } else if other.exp10 > self.exp10 {
      let diff = u32::try_from(i64::from(other.exp10) - i64::from(self.exp10)).ok();
      match diff
        .and_then(|d| 10_u128.checked_pow(d))
        .and_then(|p| other.coeff.checked_mul(p))
      {
        Some(scaled) => self.coeff.cmp(&scaled),
        None => Ordering::Less,
      }
    } else {
      self.coeff.cmp(&other.coeff)
    }
  }

  fn is_multiple_of(self, divisor: Self) -> bool {
    if self.coeff == 0 {
      return true;
    }
    if divisor.coeff == 0 || self.exp10 < divisor.exp10 {
      return false;
    }
    let Ok(diff) = u32::try_from(i64::from(self.exp10) - i64::from(divisor.exp10)) else {
      return false;
    };
    let m = divisor.coeff;
    mul_mod(self.coeff % m, pow10_mod(diff, m), m) == 0
  }
}

impl Ord for Decimal {
  fn cmp(&self, other: &Self) -> Ordering {
    if self == other {
      return Ordering::Equal;
    }
    if self.coeff == 0 {
      return if other.neg { Ordering::Greater } else { Ordering::Less };
    }
    if other.coeff == 0 {
      return if self.neg { Ordering::Less } else { Ordering::Greater };
    }
    if self.neg != other.neg {
      return if self.neg { Ordering::Less } else { Ordering::Greater };
    }
    let abs_ord = self.cmp_abs(*other);
    if self.neg { abs_ord.reverse() } else { abs_ord }
  }
}

impl PartialOrd for Decimal {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

fn digits10(mut n: u128) -> u32 {
  let mut count = 1;
  while n >= 10 {
    n /= 10;
    count += 1;
  }
  count
}

fn add_mod(a: u128, b: u128, m: u128) -> u128 {
  let a = a % m;
  let b = b % m;
  let rem = m - a;
  if b >= rem { b - rem } else { a + b }
}

fn mul_mod(mut a: u128, mut b: u128, m: u128) -> u128 {
  if m == 1 {
    return 0;
  }
  a %= m;
  b %= m;
  let mut acc = 0_u128;
  while b > 0 {
    if b & 1 == 1 {
      acc = add_mod(acc, a, m);
    }
    a = add_mod(a, a, m);
    b >>= 1;
  }
  acc
}

fn pow10_mod(mut exp: u32, m: u128) -> u128 {
  if m == 1 {
    return 0;
  }
  let mut base = 10 % m;
  let mut res = 1 % m;
  while exp > 0 {
    if exp & 1 == 1 {
      res = mul_mod(res, base, m);
    }
    base = mul_mod(base, base, m);
    exp >>= 1;
  }
  res
}

fn count_json_nodes(root: &Value) -> usize {
  let mut count = 0_usize;
  let mut stack = vec![root];
  while let Some(node) = stack.pop() {
    count = count.saturating_add(1);
    match node {
      Value::Array(items) => stack.extend(items.iter()),
      Value::Object(map) => stack.extend(map.values()),
      _ => {}
    }
  }
  count
}

#[derive(Clone, Copy)]
struct MemoEntry {
  matched: bool,
  rel_ref_depth: u8,
}

struct EvalBudget {
  steps: usize,
  limit: usize,
  peak_depth: usize,
  memo: HashMap<(*const CompiledNode, *const Value), MemoEntry>,
}

impl EvalBudget {
  fn for_value(value: &Value) -> Self {
    let instance_nodes = count_json_nodes(value);
    let limit = instance_nodes
      .saturating_mul(EVAL_STEPS_PER_NODE)
      .clamp(MIN_EVAL_STEPS, MAX_EVAL_STEPS);
    Self {
      steps: 0,
      limit,
      peak_depth: 0,
      memo: HashMap::new(),
    }
  }

  fn tick(&mut self) -> Result<(), String> {
    self.steps += 1;
    if self.steps > self.limit {
      Err(format!("maximum evaluation steps ({}) exceeded", self.limit))
    } else {
      Ok(())
    }
  }
}

enum ValidationSink<'a> {
  Collect(&'a mut Vec<String>),
  FailFast { failed: bool },
}

impl ValidationSink<'_> {
  fn push_str(&mut self, path: &str, message: &str) {
    match self {
      Self::Collect(errors) => push_err(errors, path, message),
      Self::FailFast { failed } => *failed = true,
    }
  }

  fn push_fmt(&mut self, path: &str, message: impl FnOnce() -> String) {
    match self {
      Self::Collect(errors) => push_err(errors, path, message()),
      Self::FailFast { failed } => *failed = true,
    }
  }

  fn should_stop(&self) -> bool {
    matches!(self, Self::FailFast { failed: true })
  }

  fn is_fail_fast(&self) -> bool {
    matches!(self, Self::FailFast { .. })
  }

  fn error_count(&self) -> usize {
    match self {
      Self::Collect(errors) => errors.len(),
      Self::FailFast { failed } => usize::from(*failed),
    }
  }
}

#[derive(Debug)]
struct CompiledSchema {
  nodes: Vec<CompiledNode>,
  root: usize,
}

#[derive(Debug)]
enum CompiledNode {
  Bool(bool),
  Ref(usize),
  Object(Box<ObjectSchema>),
}

#[derive(Debug, Default)]
struct ObjectSchema {
  types: Option<Vec<JsonType>>,
  enum_values: Option<Vec<Value>>,
  const_value: Option<Value>,
  properties: Vec<(String, CompiledNode)>,
  required: Vec<String>,
  additional_properties: Option<AdditionalSchema>,
  pattern_properties: Vec<(Regex, CompiledNode)>,
  property_names: Option<CompiledNode>,
  min_properties: Option<usize>,
  max_properties: Option<usize>,
  dependencies: Vec<(String, Dependency)>,
  items: Option<ItemsSchema>,
  additional_items: Option<AdditionalSchema>,
  min_items: Option<usize>,
  max_items: Option<usize>,
  unique_items: bool,
  contains: Option<CompiledNode>,
  min_length: Option<usize>,
  max_length: Option<usize>,
  pattern: Option<Regex>,
  minimum: Option<(Decimal, bool)>,
  maximum: Option<(Decimal, bool)>,
  exclusive_minimum: Option<Decimal>,
  exclusive_maximum: Option<Decimal>,
  multiple_of: Option<Decimal>,
  all_of: Vec<CompiledNode>,
  any_of: Option<Vec<CompiledNode>>,
  one_of: Option<Vec<CompiledNode>>,
  not: Option<CompiledNode>,
  if_schema: Option<CompiledNode>,
  then_schema: Option<CompiledNode>,
  else_schema: Option<CompiledNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonType {
  Null,
  Boolean,
  Object,
  Array,
  Number,
  String,
  Integer,
}

impl JsonType {
  fn parse(name: &str) -> Result<Self, String> {
    match name {
      "null" => Ok(Self::Null),
      "boolean" => Ok(Self::Boolean),
      "object" => Ok(Self::Object),
      "array" => Ok(Self::Array),
      "number" => Ok(Self::Number),
      "string" => Ok(Self::String),
      "integer" => Ok(Self::Integer),
      other => Err(format!("unknown JSON type `{other}`")),
    }
  }

  fn matches(self, value: &Value) -> bool {
    match (self, value) {
      (Self::Null, Value::Null) => true,
      (Self::Boolean, Value::Bool(_)) => true,
      (Self::Object, Value::Object(_)) => true,
      (Self::Array, Value::Array(_)) => true,
      (Self::String, Value::String(_)) => true,
      (Self::Number, Value::Number(n)) => Decimal::from_number(n).is_ok(),
      (Self::Integer, Value::Number(n)) => Decimal::from_number(n).is_ok_and(Decimal::is_integer),
      _ => false,
    }
  }
}

#[derive(Debug)]
enum AdditionalSchema {
  Bool(bool),
  Schema(CompiledNode),
}

#[derive(Debug)]
enum Dependency {
  Properties(Vec<String>),
  Schema(CompiledNode),
}

#[derive(Debug)]
enum ItemsSchema {
  Single(CompiledNode),
  Tuple(Vec<CompiledNode>),
}

struct Compiler<'a> {
  root: &'a Value,
  nodes: Vec<CompiledNode>,
  ref_slots: HashMap<String, usize>,
}

impl CompiledSchema {
  fn compile(root: &Value) -> Result<Self, String> {
    let mut compiler = Compiler {
      root,
      nodes: Vec::new(),
      ref_slots: HashMap::new(),
    };
    let root_slot = 0;
    compiler.nodes.push(CompiledNode::Bool(true));
    compiler.ref_slots.insert("#".to_string(), root_slot);
    let root_node = compiler.compile_node(root, true)?;
    compiler.nodes[root_slot] = root_node;

    let compiled = Self {
      nodes: compiler.nodes,
      root: root_slot,
    };
    compiled.check_non_descending_cycles()?;
    Ok(compiled)
  }

  fn check_non_descending_cycles(&self) -> Result<(), String> {
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut state = vec![0_u8; self.nodes.len()];
    for slot in 0..self.nodes.len() {
      if state[slot] == 0 {
        self.dfs_slot(slot, &mut state)?;
      }
    }
    Ok(())
  }

  fn dfs_slot(&self, slot: usize, state: &mut [u8]) -> Result<(), String> {
    if state[slot] == 1 {
      return Err("cyclic $ref without value descent".to_string());
    }
    if state[slot] == 2 {
      return Ok(());
    }
    state[slot] = 1;
    self.dfs_node(&self.nodes[slot], state)?;
    state[slot] = 2;
    Ok(())
  }

  fn dfs_node(&self, node: &CompiledNode, state: &mut [u8]) -> Result<(), String> {
    match node {
      CompiledNode::Bool(_) => Ok(()),
      CompiledNode::Ref(slot) => self.dfs_slot(*slot, state),
      CompiledNode::Object(schema) => {
        for sub in &schema.all_of {
          self.dfs_node(sub, state)?;
        }
        if let Some(branches) = &schema.any_of {
          for sub in branches {
            self.dfs_node(sub, state)?;
          }
        }
        if let Some(branches) = &schema.one_of {
          for sub in branches {
            self.dfs_node(sub, state)?;
          }
        }
        if let Some(sub) = &schema.not {
          self.dfs_node(sub, state)?;
        }
        if let Some(sub) = &schema.if_schema {
          self.dfs_node(sub, state)?;
        }
        if let Some(sub) = &schema.then_schema {
          self.dfs_node(sub, state)?;
        }
        if let Some(sub) = &schema.else_schema {
          self.dfs_node(sub, state)?;
        }
        for (_, dep) in &schema.dependencies {
          if let Dependency::Schema(sub) = dep {
            self.dfs_node(sub, state)?;
          }
        }
        Ok(())
      }
    }
  }

  fn validate(&self, value: &Value) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    let mut budget = EvalBudget::for_value(value);
    let mut sink = ValidationSink::Collect(&mut errors);
    if let Err(hard) = self.validate_node(&self.nodes[self.root], value, "", 0, &mut budget, &mut sink) {
      return Err(vec![hard]);
    }
    if errors.is_empty() { Ok(()) } else { Err(errors) }
  }

  #[cfg(test)]
  fn validate_with_budget_limit(&self, value: &Value, limit: usize) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    let mut budget = EvalBudget {
      steps: 0,
      limit,
      peak_depth: 0,
      memo: HashMap::new(),
    };
    let mut sink = ValidationSink::Collect(&mut errors);
    if let Err(hard) = self.validate_node(&self.nodes[self.root], value, "", 0, &mut budget, &mut sink) {
      return Err(vec![hard]);
    }
    if errors.is_empty() { Ok(()) } else { Err(errors) }
  }

  fn validate_node(
    &self,
    node: &CompiledNode,
    value: &Value,
    path: &str,
    depth: usize,
    budget: &mut EvalBudget,
    sink: &mut ValidationSink<'_>,
  ) -> Result<(), String> {
    budget.tick()?;
    match node {
      CompiledNode::Bool(true) => Ok(()),
      CompiledNode::Bool(false) => {
        sink.push_str(path, "value is disallowed by false schema");
        Ok(())
      }
      CompiledNode::Ref(slot) => {
        if depth >= MAX_REF_DEPTH {
          return Err(format_err(
            path,
            format!("maximum $ref depth ({MAX_REF_DEPTH}) exceeded"),
          ));
        }
        let next_depth = depth + 1;
        budget.peak_depth = budget.peak_depth.max(next_depth);
        self.validate_node(&self.nodes[*slot], value, path, next_depth, budget, sink)
      }
      CompiledNode::Object(schema) => {
        if value.is_object() || value.is_array() {
          let key = (std::ptr::from_ref(node), std::ptr::from_ref(value));
          if let Some(&entry) = budget.memo.get(&key)
            && depth.saturating_add(usize::from(entry.rel_ref_depth)) <= MAX_REF_DEPTH
          {
            budget.peak_depth = budget.peak_depth.max(depth + usize::from(entry.rel_ref_depth));
            if entry.matched {
              return Ok(());
            }
            if sink.is_fail_fast() {
              sink.push_str(path, "");
              return Ok(());
            }
          }
          let caller_peak = budget.peak_depth;
          budget.peak_depth = depth;
          let errors_before = sink.error_count();
          let res = self.validate_object_schema(schema, value, path, depth, budget, sink);
          if let Err(hard) = res {
            budget.peak_depth = caller_peak;
            return Err(hard);
          }
          let rel = budget.peak_depth.saturating_sub(depth).min(MAX_REF_DEPTH) as u8;
          let matched = sink.error_count() == errors_before;
          budget.peak_depth = caller_peak.max(budget.peak_depth);
          if budget.memo.len() < MAX_MEMO_ENTRIES {
            budget.memo.insert(
              key,
              MemoEntry {
                matched,
                rel_ref_depth: rel,
              },
            );
          }
          Ok(())
        } else {
          self.validate_object_schema(schema, value, path, depth, budget, sink)
        }
      }
    }
  }

  fn validate_object_schema(
    &self,
    schema: &ObjectSchema,
    value: &Value,
    path: &str,
    depth: usize,
    budget: &mut EvalBudget,
    sink: &mut ValidationSink<'_>,
  ) -> Result<(), String> {
    if let Some(types) = &schema.types
      && !types.iter().any(|ty| ty.matches(value))
    {
      sink.push_str(path, "value does not match expected type");
      if sink.should_stop() {
        return Ok(());
      }
    }

    if let Some(expected) = &schema.const_value
      && !json_eq(value, expected)
    {
      sink.push_str(path, "value does not match const");
      if sink.should_stop() {
        return Ok(());
      }
    }

    if let Some(allowed) = &schema.enum_values
      && !allowed.iter().any(|candidate| json_eq(value, candidate))
    {
      sink.push_str(path, "value is not one of the allowed enum values");
      if sink.should_stop() {
        return Ok(());
      }
    }

    if let Value::String(text) = value {
      if schema.min_length.is_some() || schema.max_length.is_some() {
        let len = text.chars().count();
        if let Some(min) = schema.min_length
          && len < min
        {
          sink.push_fmt(path, || format!("string length {len} is less than minLength {min}"));
          if sink.should_stop() {
            return Ok(());
          }
        }
        if let Some(max) = schema.max_length
          && len > max
        {
          sink.push_fmt(path, || format!("string length {len} is greater than maxLength {max}"));
          if sink.should_stop() {
            return Ok(());
          }
        }
      }
      if let Some(regex) = &schema.pattern
        && !regex.is_match(text)
      {
        sink.push_str(path, "string does not match pattern");
        if sink.should_stop() {
          return Ok(());
        }
      }
    }

    if let Value::Number(num) = value
      && let Ok(val) = Decimal::from_number(num)
    {
      if let Some((min, exclusive)) = schema.minimum
        && (if exclusive { val <= min } else { val < min })
      {
        sink.push_fmt(path, || format!("number {num} violates minimum"));
        if sink.should_stop() {
          return Ok(());
        }
      }
      if let Some((max, exclusive)) = schema.maximum
        && (if exclusive { val >= max } else { val > max })
      {
        sink.push_fmt(path, || format!("number {num} violates maximum"));
        if sink.should_stop() {
          return Ok(());
        }
      }
      if let Some(ex_min) = schema.exclusive_minimum
        && val <= ex_min
      {
        sink.push_fmt(path, || format!("number {num} violates exclusiveMinimum"));
        if sink.should_stop() {
          return Ok(());
        }
      }
      if let Some(ex_max) = schema.exclusive_maximum
        && val >= ex_max
      {
        sink.push_fmt(path, || format!("number {num} violates exclusiveMaximum"));
        if sink.should_stop() {
          return Ok(());
        }
      }
      if let Some(divisor) = schema.multiple_of
        && !val.is_multiple_of(divisor)
      {
        sink.push_fmt(path, || format!("number {num} violates multipleOf"));
        if sink.should_stop() {
          return Ok(());
        }
      }
    }

    if let Value::Object(map) = value {
      self.validate_object_value(schema, value, map, path, depth, budget, sink)?;
      if sink.should_stop() {
        return Ok(());
      }
    }

    if let Value::Array(items) = value {
      self.validate_array_value(schema, items, path, depth, budget, sink)?;
      if sink.should_stop() {
        return Ok(());
      }
    }

    for sub in &schema.all_of {
      self.validate_node(sub, value, path, depth, budget, sink)?;
      if sink.should_stop() {
        return Ok(());
      }
    }

    if let Some(branches) = &schema.any_of {
      let mut any_ok = false;
      for sub in branches {
        if self.matches_node(sub, value, depth, budget)? {
          any_ok = true;
          break;
        }
      }
      if !any_ok {
        sink.push_str(path, "value does not match any schema in anyOf");
        if sink.should_stop() {
          return Ok(());
        }
      }
    }

    if let Some(branches) = &schema.one_of {
      let mut matched = 0_usize;
      let fail_fast = sink.is_fail_fast();
      for sub in branches {
        if self.matches_node(sub, value, depth, budget)? {
          matched += 1;
          if fail_fast && matched > 1 {
            break;
          }
        }
      }
      if matched != 1 {
        sink.push_fmt(path, || format!("value matched {matched} schemas in oneOf, expected 1"));
        if sink.should_stop() {
          return Ok(());
        }
      }
    }

    if let Some(not_schema) = &schema.not
      && self.matches_node(not_schema, value, depth, budget)?
    {
      sink.push_str(path, "value must not match schema in not");
      if sink.should_stop() {
        return Ok(());
      }
    }

    if let Some(if_schema) = &schema.if_schema {
      if self.matches_node(if_schema, value, depth, budget)? {
        if let Some(then_schema) = &schema.then_schema {
          self.validate_node(then_schema, value, path, depth, budget, sink)?;
        }
      } else if let Some(else_schema) = &schema.else_schema {
        self.validate_node(else_schema, value, path, depth, budget, sink)?;
      }
    }

    Ok(())
  }

  #[allow(clippy::too_many_arguments)]
  fn validate_object_value(
    &self,
    schema: &ObjectSchema,
    value: &Value,
    map: &Map<String, Value>,
    path: &str,
    depth: usize,
    budget: &mut EvalBudget,
    sink: &mut ValidationSink<'_>,
  ) -> Result<(), String> {
    if let Some(min) = schema.min_properties
      && map.len() < min
    {
      sink.push_fmt(path, || {
        format!("object has {} properties, fewer than minProperties {min}", map.len())
      });
      if sink.should_stop() {
        return Ok(());
      }
    }
    if let Some(max) = schema.max_properties
      && map.len() > max
    {
      sink.push_fmt(path, || {
        format!("object has {} properties, more than maxProperties {max}", map.len())
      });
      if sink.should_stop() {
        return Ok(());
      }
    }
    for req in &schema.required {
      if !map.contains_key(req) {
        sink.push_fmt(path, || format!("missing required property `{req}`"));
        if sink.should_stop() {
          return Ok(());
        }
      }
    }
    for (key, dep) in &schema.dependencies {
      if let Dependency::Properties(required) = dep
        && map.contains_key(key)
      {
        for req in required {
          if !map.contains_key(req) {
            sink.push_fmt(path, || format!("property `{key}` requires property `{req}`"));
            if sink.should_stop() {
              return Ok(());
            }
          }
        }
      }
    }
    // Evaluate cheap scalar property discriminators before recursing into
    // nested object/array subtrees so non-matching anyOf/oneOf branches fail
    // fast without traversing child subtrees.
    for (prop_name, prop_schema) in &schema.properties {
      if let Some(val) = map.get(prop_name)
        && !val.is_object()
        && !val.is_array()
      {
        let child = if sink.is_fail_fast() {
          String::new()
        } else {
          child_path(path, prop_name)
        };
        self.validate_node(prop_schema, val, &child, depth, budget, sink)?;
        if sink.should_stop() {
          return Ok(());
        }
      }
    }
    if let Some(prop_names) = &schema.property_names {
      for key in map.keys() {
        let key_val = Value::String(key.clone());
        let child = if sink.is_fail_fast() {
          String::new()
        } else {
          child_path(path, key)
        };
        self.validate_node(prop_names, &key_val, &child, depth, budget, sink)?;
        if sink.should_stop() {
          return Ok(());
        }
      }
    }
    for (key, val) in map {
      let mut matched = false;
      let is_compound = val.is_object() || val.is_array();
      let child = if sink.is_fail_fast() {
        String::new()
      } else {
        child_path(path, key)
      };
      for (prop_name, prop_schema) in &schema.properties {
        if prop_name == key {
          matched = true;
          if is_compound {
            self.validate_node(prop_schema, val, &child, depth, budget, sink)?;
            if sink.should_stop() {
              return Ok(());
            }
          }
        }
      }
      for (regex, pat_schema) in &schema.pattern_properties {
        if regex.is_match(key) {
          matched = true;
          self.validate_node(pat_schema, val, &child, depth, budget, sink)?;
          if sink.should_stop() {
            return Ok(());
          }
        }
      }
      if !matched && let Some(additional) = &schema.additional_properties {
        match additional {
          AdditionalSchema::Bool(true) => {}
          AdditionalSchema::Bool(false) => {
            sink.push_fmt(&child, || format!("additional property `{key}` is not allowed"));
            if sink.should_stop() {
              return Ok(());
            }
          }
          AdditionalSchema::Schema(sub) => {
            self.validate_node(sub, val, &child, depth, budget, sink)?;
            if sink.should_stop() {
              return Ok(());
            }
          }
        }
      }
    }
    for (key, dep) in &schema.dependencies {
      if let Dependency::Schema(sub) = dep
        && map.contains_key(key)
      {
        self.validate_node(sub, value, path, depth, budget, sink)?;
        if sink.should_stop() {
          return Ok(());
        }
      }
    }
    Ok(())
  }

  fn validate_array_value(
    &self,
    schema: &ObjectSchema,
    items: &[Value],
    path: &str,
    depth: usize,
    budget: &mut EvalBudget,
    sink: &mut ValidationSink<'_>,
  ) -> Result<(), String> {
    if let Some(min) = schema.min_items
      && items.len() < min
    {
      sink.push_fmt(path, || {
        format!("array has {} items, fewer than minItems {min}", items.len())
      });
      if sink.should_stop() {
        return Ok(());
      }
    }
    if let Some(max) = schema.max_items
      && items.len() > max
    {
      sink.push_fmt(path, || {
        format!("array has {} items, more than maxItems {max}", items.len())
      });
      if sink.should_stop() {
        return Ok(());
      }
    }
    if schema.unique_items {
      let mut seen = HashSet::with_capacity(items.len());
      for item in items {
        if !seen.insert(normalized_canonical_json(item)) {
          sink.push_str(path, "array items are not unique");
          if sink.should_stop() {
            return Ok(());
          }
          break;
        }
      }
    }
    if let Some(items_schema) = &schema.items {
      match items_schema {
        ItemsSchema::Single(sub) => {
          for (idx, item) in items.iter().enumerate() {
            let child = if sink.is_fail_fast() {
              String::new()
            } else {
              format!("{path}/{idx}")
            };
            self.validate_node(sub, item, &child, depth, budget, sink)?;
            if sink.should_stop() {
              return Ok(());
            }
          }
        }
        ItemsSchema::Tuple(schemas) => {
          for (idx, item) in items.iter().enumerate() {
            let child = if sink.is_fail_fast() {
              String::new()
            } else {
              format!("{path}/{idx}")
            };
            if let Some(sub) = schemas.get(idx) {
              self.validate_node(sub, item, &child, depth, budget, sink)?;
              if sink.should_stop() {
                return Ok(());
              }
            } else if let Some(additional) = &schema.additional_items {
              match additional {
                AdditionalSchema::Bool(true) => {}
                AdditionalSchema::Bool(false) => {
                  sink.push_str(&child, "additional array item is not allowed");
                  if sink.should_stop() {
                    return Ok(());
                  }
                }
                AdditionalSchema::Schema(sub) => {
                  self.validate_node(sub, item, &child, depth, budget, sink)?;
                  if sink.should_stop() {
                    return Ok(());
                  }
                }
              }
            }
          }
        }
      }
    }
    if let Some(contains) = &schema.contains {
      let mut any_match = false;
      for item in items {
        if self.matches_node(contains, item, depth, budget)? {
          any_match = true;
          break;
        }
      }
      if !any_match {
        sink.push_str(path, "array does not contain a matching item");
      }
    }
    Ok(())
  }

  fn matches_node(
    &self,
    node: &CompiledNode,
    value: &Value,
    depth: usize,
    budget: &mut EvalBudget,
  ) -> Result<bool, String> {
    let mut sink = ValidationSink::FailFast { failed: false };
    self.validate_node(node, value, "", depth, budget, &mut sink)?;
    Ok(!sink.should_stop())
  }
}

impl<'a> Compiler<'a> {
  fn compile_node(&mut self, value: &'a Value, is_root: bool) -> Result<CompiledNode, String> {
    match value {
      Value::Bool(b) => Ok(CompiledNode::Bool(*b)),
      Value::Object(map) => self.compile_object(map, is_root),
      _ => Err("JSON schema must be a boolean or object".to_string()),
    }
  }

  fn compile_object(&mut self, map: &'a Map<String, Value>, is_root: bool) -> Result<CompiledNode, String> {
    for (key, val) in map {
      if !is_known_keyword(key) {
        return Err(format!("unsupported keyword `{key}`"));
      }
      validate_annotation_keyword(key, val)?;
    }

    for def_key in ["definitions", "$defs"] {
      if let Some(Value::Object(defs)) = map.get(def_key) {
        for (name, sub) in defs {
          if is_root {
            let escaped = name.replace('~', "~0").replace('/', "~1");
            let pointer = format!("#/{def_key}/{escaped}");
            self.compile_ref(&pointer)?;
          } else {
            self.compile_node(sub, false)?;
          }
        }
      }
    }

    if let Some(ref_val) = map.get("$ref") {
      // Draft-07 §8.3: $ref ignores sibling keywords after known-keyword
      // validation.
      let pointer = ref_val.as_str().ok_or_else(|| "`$ref` must be a string".to_string())?;
      let slot = self.compile_ref(pointer)?;
      return Ok(CompiledNode::Ref(slot));
    }

    let mut schema = ObjectSchema::default();

    if let Some(ty_val) = map.get("type") {
      schema.types = Some(match ty_val {
        Value::String(s) => vec![JsonType::parse(s)?],
        Value::Array(arr) => {
          if arr.is_empty() {
            return Err("`type` array must not be empty".to_string());
          }
          let mut parsed = Vec::with_capacity(arr.len());
          for item in arr {
            let s = item
              .as_str()
              .ok_or_else(|| "`type` array elements must be strings".to_string())?;
            parsed.push(JsonType::parse(s)?);
          }
          parsed
        }
        _ => return Err("`type` must be a string or array of strings".to_string()),
      });
    }

    if let Some(enum_val) = map.get("enum") {
      let arr = enum_val
        .as_array()
        .ok_or_else(|| "`enum` must be an array".to_string())?;
      if arr.is_empty() {
        return Err("`enum` must not be empty".to_string());
      }
      schema.enum_values = Some(arr.clone());
    }

    if let Some(const_val) = map.get("const") {
      schema.const_value = Some(const_val.clone());
    }

    if let Some(props_val) = map.get("properties") {
      let props = props_val
        .as_object()
        .ok_or_else(|| "`properties` must be an object".to_string())?;
      for (k, v) in props {
        schema.properties.push((k.clone(), self.compile_node(v, false)?));
      }
    }

    if let Some(req_val) = map.get("required") {
      let arr = req_val
        .as_array()
        .ok_or_else(|| "`required` must be an array".to_string())?;
      for item in arr {
        let s = item
          .as_str()
          .ok_or_else(|| "`required` elements must be strings".to_string())?;
        schema.required.push(s.to_string());
      }
    }

    if let Some(add_val) = map.get("additionalProperties") {
      schema.additional_properties = Some(match add_val {
        Value::Bool(b) => AdditionalSchema::Bool(*b),
        other => AdditionalSchema::Schema(self.compile_node(other, false)?),
      });
    }

    if let Some(pat_props_val) = map.get("patternProperties") {
      let pat_props = pat_props_val
        .as_object()
        .ok_or_else(|| "`patternProperties` must be an object".to_string())?;
      for (pat, v) in pat_props {
        let regex = Regex::new(pat).map_err(|err| format!("invalid patternProperties regex `{pat}`: {err}"))?;
        schema.pattern_properties.push((regex, self.compile_node(v, false)?));
      }
    }

    if let Some(prop_names) = map.get("propertyNames") {
      schema.property_names = Some(self.compile_node(prop_names, false)?);
    }

    if let Some(v) = map.get("minProperties") {
      schema.min_properties = Some(as_non_negative_usize(v, "minProperties")?);
    }
    if let Some(v) = map.get("maxProperties") {
      schema.max_properties = Some(as_non_negative_usize(v, "maxProperties")?);
    }

    if let Some(deps_val) = map.get("dependencies") {
      let deps = deps_val
        .as_object()
        .ok_or_else(|| "`dependencies` must be an object".to_string())?;
      for (k, v) in deps {
        let dep = match v {
          Value::Array(arr) => {
            let mut reqs = Vec::with_capacity(arr.len());
            for item in arr {
              let s = item
                .as_str()
                .ok_or_else(|| "`dependencies` array elements must be strings".to_string())?;
              reqs.push(s.to_string());
            }
            Dependency::Properties(reqs)
          }
          other => Dependency::Schema(self.compile_node(other, false)?),
        };
        schema.dependencies.push((k.clone(), dep));
      }
    }

    if let Some(items_val) = map.get("items") {
      schema.items = Some(match items_val {
        Value::Array(arr) => {
          let mut tuple = Vec::with_capacity(arr.len());
          for item in arr {
            tuple.push(self.compile_node(item, false)?);
          }
          ItemsSchema::Tuple(tuple)
        }
        other => ItemsSchema::Single(self.compile_node(other, false)?),
      });
    }

    if let Some(add_items) = map.get("additionalItems") {
      schema.additional_items = Some(match add_items {
        Value::Bool(b) => AdditionalSchema::Bool(*b),
        other => AdditionalSchema::Schema(self.compile_node(other, false)?),
      });
    }

    if let Some(v) = map.get("minItems") {
      schema.min_items = Some(as_non_negative_usize(v, "minItems")?);
    }
    if let Some(v) = map.get("maxItems") {
      schema.max_items = Some(as_non_negative_usize(v, "maxItems")?);
    }
    if let Some(v) = map.get("uniqueItems") {
      schema.unique_items = v
        .as_bool()
        .ok_or_else(|| "`uniqueItems` must be a boolean".to_string())?;
    }
    if let Some(v) = map.get("contains") {
      schema.contains = Some(self.compile_node(v, false)?);
    }

    if let Some(v) = map.get("minLength") {
      schema.min_length = Some(as_non_negative_usize(v, "minLength")?);
    }
    if let Some(v) = map.get("maxLength") {
      schema.max_length = Some(as_non_negative_usize(v, "maxLength")?);
    }
    if let Some(v) = map.get("pattern") {
      let pat = v.as_str().ok_or_else(|| "`pattern` must be a string".to_string())?;
      schema.pattern = Some(Regex::new(pat).map_err(|err| format!("invalid pattern regex `{pat}`: {err}"))?);
    }

    let mut draft4_ex_min: Option<bool> = None;
    let mut draft4_ex_max: Option<bool> = None;
    if let Some(v) = map.get("exclusiveMinimum") {
      match v {
        Value::Bool(b) => draft4_ex_min = Some(*b),
        Value::Number(n) => schema.exclusive_minimum = Some(Decimal::from_number(n)?),
        _ => return Err("`exclusiveMinimum` must be a number or boolean".to_string()),
      }
    }
    if let Some(v) = map.get("exclusiveMaximum") {
      match v {
        Value::Bool(b) => draft4_ex_max = Some(*b),
        Value::Number(n) => schema.exclusive_maximum = Some(Decimal::from_number(n)?),
        _ => return Err("`exclusiveMaximum` must be a number or boolean".to_string()),
      }
    }
    if let Some(v) = map.get("minimum") {
      let n = v.as_number().ok_or_else(|| "`minimum` must be a number".to_string())?;
      schema.minimum = Some((Decimal::from_number(n)?, draft4_ex_min.unwrap_or(false)));
    } else if draft4_ex_min.is_some() {
      return Err("boolean `exclusiveMinimum` requires `minimum`".to_string());
    }
    if let Some(v) = map.get("maximum") {
      let n = v.as_number().ok_or_else(|| "`maximum` must be a number".to_string())?;
      schema.maximum = Some((Decimal::from_number(n)?, draft4_ex_max.unwrap_or(false)));
    } else if draft4_ex_max.is_some() {
      return Err("boolean `exclusiveMaximum` requires `maximum`".to_string());
    }
    if let Some(v) = map.get("multipleOf") {
      let n = v
        .as_number()
        .ok_or_else(|| "`multipleOf` must be a number".to_string())?;
      let d = Decimal::from_number(n)?;
      if !d.is_positive() {
        return Err("`multipleOf` must be strictly greater than 0".to_string());
      }
      schema.multiple_of = Some(d);
    }

    if let Some(v) = map.get("allOf") {
      schema.all_of = self.compile_schema_array(v, "allOf")?;
    }
    if let Some(v) = map.get("anyOf") {
      schema.any_of = Some(self.compile_schema_array(v, "anyOf")?);
    }
    if let Some(v) = map.get("oneOf") {
      schema.one_of = Some(self.compile_schema_array(v, "oneOf")?);
    }
    if let Some(v) = map.get("not") {
      schema.not = Some(self.compile_node(v, false)?);
    }
    if let Some(v) = map.get("if") {
      schema.if_schema = Some(self.compile_node(v, false)?);
    }
    if let Some(v) = map.get("then") {
      schema.then_schema = Some(self.compile_node(v, false)?);
    }
    if let Some(v) = map.get("else") {
      schema.else_schema = Some(self.compile_node(v, false)?);
    }

    Ok(CompiledNode::Object(Box::new(schema)))
  }

  fn compile_schema_array(&mut self, value: &'a Value, keyword: &str) -> Result<Vec<CompiledNode>, String> {
    let arr = value
      .as_array()
      .ok_or_else(|| format!("`{keyword}` must be an array"))?;
    if arr.is_empty() {
      return Err(format!("`{keyword}` must not be empty"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
      out.push(self.compile_node(item, false)?);
    }
    Ok(out)
  }

  fn compile_ref(&mut self, pointer: &str) -> Result<usize, String> {
    if !pointer.starts_with('#') {
      return Err(format!("unsupported external `$ref`: `{pointer}`"));
    }
    if let Some(&slot) = self.ref_slots.get(pointer) {
      return Ok(slot);
    }
    let target = resolve_local_pointer(self.root, pointer)?;
    let slot = self.nodes.len();
    self.nodes.push(CompiledNode::Bool(true));
    self.ref_slots.insert(pointer.to_string(), slot);
    let compiled = self.compile_node(target, false)?;
    self.nodes[slot] = compiled;
    Ok(slot)
  }
}

fn is_known_keyword(key: &str) -> bool {
  matches!(
    key,
    "type"
      | "enum"
      | "const"
      | "properties"
      | "required"
      | "additionalProperties"
      | "patternProperties"
      | "propertyNames"
      | "minProperties"
      | "maxProperties"
      | "dependencies"
      | "items"
      | "additionalItems"
      | "minItems"
      | "maxItems"
      | "uniqueItems"
      | "contains"
      | "minLength"
      | "maxLength"
      | "pattern"
      | "minimum"
      | "maximum"
      | "exclusiveMinimum"
      | "exclusiveMaximum"
      | "multipleOf"
      | "allOf"
      | "anyOf"
      | "oneOf"
      | "not"
      | "if"
      | "then"
      | "else"
      | "definitions"
      | "$defs"
      | "$ref"
      | "$schema"
      | "$id"
      | "id"
      | "title"
      | "description"
      | "default"
      | "examples"
      | "$comment"
      | "format"
      | "readOnly"
      | "writeOnly"
      | "deprecated"
      | "contentMediaType"
      | "contentEncoding"
  )
}

fn validate_annotation_keyword(key: &str, value: &Value) -> Result<(), String> {
  match key {
    "definitions" | "$defs" if !value.is_object() => Err(format!("`{key}` must be an object")),
    "$schema" | "$id" | "id" | "title" | "description" | "$comment" | "format" | "contentMediaType"
    | "contentEncoding"
      if !value.is_string() =>
    {
      Err(format!("`{key}` must be a string"))
    }
    "examples" if !value.is_array() => Err("`examples` must be an array".to_string()),
    "readOnly" | "writeOnly" | "deprecated" if !value.is_boolean() => Err(format!("`{key}` must be a boolean")),
    _ => Ok(()),
  }
}

fn resolve_local_pointer<'a>(root: &'a Value, pointer: &str) -> Result<&'a Value, String> {
  if pointer == "#" {
    return Ok(root);
  }
  let rest = pointer
    .strip_prefix("#/")
    .ok_or_else(|| format!("invalid local `$ref` pointer `{pointer}`"))?;
  let mut current = root;
  for raw_segment in rest.split('/') {
    let segment = unescape_pointer_segment(raw_segment)?;
    current = match current {
      Value::Object(map) => map
        .get(&segment)
        .ok_or_else(|| format!("unresolved local `$ref` pointer `{pointer}`"))?,
      Value::Array(arr) => {
        let index: usize = segment
          .parse()
          .map_err(|_| format!("invalid array index in `$ref` pointer `{pointer}`"))?;
        arr
          .get(index)
          .ok_or_else(|| format!("unresolved local `$ref` pointer `{pointer}`"))?
      }
      _ => return Err(format!("unresolved local `$ref` pointer `{pointer}`")),
    };
  }
  Ok(current)
}

fn unescape_pointer_segment(segment: &str) -> Result<String, String> {
  let mut out = String::with_capacity(segment.len());
  let mut chars = segment.chars();
  while let Some(ch) = chars.next() {
    if ch == '~' {
      match chars.next() {
        Some('0') => out.push('~'),
        Some('1') => out.push('/'),
        _ => return Err(format!("invalid escape in JSON pointer segment `{segment}`")),
      }
    } else {
      out.push(ch);
    }
  }
  Ok(out)
}

fn as_non_negative_usize(value: &Value, keyword: &str) -> Result<usize, String> {
  let Some(num) = value.as_number() else {
    return Err(format!("`{keyword}` must be a non-negative integer"));
  };
  let d = Decimal::from_number(num)?;
  if d.neg || !d.is_integer() {
    return Err(format!("`{keyword}` must be a non-negative integer"));
  }
  if d.coeff == 0 {
    return Ok(0);
  }
  let pow = 10_u128
    .checked_pow(d.exp10 as u32)
    .and_then(|p| d.coeff.checked_mul(p))
    .ok_or_else(|| format!("`{keyword}` is out of range"))?;
  usize::try_from(pow).map_err(|_| format!("`{keyword}` is out of range"))
}

fn json_number_eq(left: &Number, right: &Number) -> bool {
  match (Decimal::from_number(left), Decimal::from_number(right)) {
    (Ok(a), Ok(b)) => a == b,
    _ => false,
  }
}

fn json_eq(left: &Value, right: &Value) -> bool {
  match (left, right) {
    (Value::Null, Value::Null) => true,
    (Value::Bool(a), Value::Bool(b)) => a == b,
    (Value::Number(a), Value::Number(b)) => json_number_eq(a, b),
    (Value::String(a), Value::String(b)) => a == b,
    (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| json_eq(x, y)),
    (Value::Object(a), Value::Object(b)) => {
      a.len() == b.len() && a.iter().all(|(k, v)| b.get(k).is_some_and(|other| json_eq(v, other)))
    }
    _ => false,
  }
}

fn child_path(parent: &str, segment: &str) -> String {
  let escaped = segment.replace('~', "~0").replace('/', "~1");
  format!("{parent}/{escaped}")
}

fn format_err(path: &str, message: impl AsRef<str>) -> String {
  if path.is_empty() {
    message.as_ref().to_string()
  } else {
    format!("{path}: {}", message.as_ref())
  }
}

fn push_err(errors: &mut Vec<String>, path: &str, message: impl AsRef<str>) {
  errors.push(format_err(path, message));
}

fn normalized_canonical_json(value: &Value) -> String {
  let mut output = String::new();
  write_canonical_json_inner(value, &mut output, true);
  output
}

pub fn canonical_json_string(value: &Value) -> String {
  let mut output = String::new();
  write_canonical_json_inner(value, &mut output, false);
  output
}

pub fn canonical_json_sha256(value: &Value) -> String {
  let mut hasher = Sha256::new();
  hasher.update(canonical_json_string(value).as_bytes());
  to_hex(&hasher.finalize())
}

fn write_canonical_json_inner(value: &Value, output: &mut String, normalize_numbers: bool) {
  match value {
    Value::Null => output.push_str("null"),
    Value::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
    Value::Number(value) => {
      if normalize_numbers && let Ok(decimal) = Decimal::from_number(value) {
        output.push_str(&decimal.format_canonical());
      } else {
        output.push_str(&value.to_string());
      }
    }
    Value::String(value) => {
      output.push_str(&serde_json::to_string(value).expect("string serialization should not fail"))
    }
    Value::Array(values) => {
      output.push('[');
      for (index, value) in values.iter().enumerate() {
        if index > 0 {
          output.push(',');
        }
        write_canonical_json_inner(value, output, normalize_numbers);
      }
      output.push(']');
    }
    Value::Object(map) => {
      output.push('{');
      let mut entries = map.iter().collect::<Vec<_>>();
      entries.sort_unstable_by_key(|(key, _)| *key);
      for (index, (key, value)) in entries.into_iter().enumerate() {
        if index > 0 {
          output.push(',');
        }
        output.push_str(&serde_json::to_string(key).expect("object key serialization should not fail"));
        output.push(':');
        write_canonical_json_inner(value, output, normalize_numbers);
      }
      output.push('}');
    }
  }
}

fn to_hex(bytes: &[u8]) -> String {
  const HEX: &[u8; 16] = b"0123456789abcdef";
  let mut output = String::with_capacity(bytes.len() * 2);
  for byte in bytes {
    output.push(HEX[(byte >> 4) as usize] as char);
    output.push(HEX[(byte & 0x0f) as usize] as char);
  }
  output
}

#[cfg(test)]
mod tests {
  use serde_json::{Value, json};

  use super::{
    CompiledSchema, SchemaValidationError, canonical_json_sha256, canonical_json_string, validate_json_schema,
  };

  #[test]
  fn validates_draft7_schema() {
    let schema = json!({
      "type": "object",
      "required": ["title"],
      "properties": { "title": { "type": "string" } }
    });

    assert!(validate_json_schema(&schema, &json!({ "title": "ok" })).is_ok());
    let err = validate_json_schema(&schema, &json!({ "title": 1 })).unwrap_err();
    assert!(matches!(err, SchemaValidationError::Validate(ref msg) if msg.contains("/title")));
  }

  #[test]
  fn canonicalizes_object_keys_before_hashing() {
    let left = json!({
      "type": "object",
      "properties": {
        "title": { "type": "string" },
        "count": { "type": "number" }
      },
      "required": ["title", "count"]
    });
    let right = json!({
      "required": ["title", "count"],
      "properties": {
        "count": { "type": "number" },
        "title": { "type": "string" }
      },
      "type": "object"
    });

    assert_eq!(canonical_json_string(&left), canonical_json_string(&right));
    assert_eq!(canonical_json_sha256(&left), canonical_json_sha256(&right));
  }

  #[test]
  fn draft7_keywords_table_driven() {
    let cases: Vec<(&str, Value, Value, bool)> = vec![
      ("bool true", json!(true), json!({"any": 1}), true),
      ("bool false", json!(false), json!(null), false),
      ("type integer accepts 1.0", json!({"type": "integer"}), json!(1.0), true),
      (
        "type integer rejects 1.5",
        json!({"type": "integer"}),
        json!(1.5),
        false,
      ),
      (
        "type integer rejects bool",
        json!({"type": "integer"}),
        json!(true),
        false,
      ),
      (
        "type array nullable",
        json!({"type": ["string", "null"]}),
        json!(null),
        true,
      ),
      ("enum numeric eq", json!({"enum": [1, "a"]}), json!(1.0), true),
      ("enum bool ne num", json!({"enum": [1]}), json!(true), false),
      ("const numeric eq", json!({"const": 2}), json!(2.0), true),
      ("const bool ne num", json!({"const": 1}), json!(true), false),
      (
        "additionalProperties false",
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": false}),
        json!({"a": 1, "b": 2}),
        false,
      ),
      (
        "patternProperties + additionalProperties",
        json!({"type": "object", "patternProperties": {"^x-": {"type": "string"}}, "additionalProperties": false}),
        json!({"x-id": "ok"}),
        true,
      ),
      (
        "propertyNames",
        json!({"type": "object", "propertyNames": {"pattern": "^[a-z]+$"}}),
        json!({"ok": 1, "BAD": 2}),
        false,
      ),
      (
        "minProperties / maxProperties",
        json!({"type": "object", "minProperties": 1, "maxProperties": 2}),
        json!({"a": 1, "b": 2, "c": 3}),
        false,
      ),
      (
        "dependencies array",
        json!({"type": "object", "dependencies": {"a": ["b"]}}),
        json!({"a": 1}),
        false,
      ),
      (
        "dependencies schema",
        json!({"type": "object", "dependencies": {"a": {"required": ["b"]}}}),
        json!({"a": 1, "b": 2}),
        true,
      ),
      (
        "tuple items + additionalItems false",
        json!({"type": "array", "items": [{"type": "integer"}, {"type": "string"}], "additionalItems": false}),
        json!([1, "a", true]),
        false,
      ),
      (
        "minItems / maxItems",
        json!({"type": "array", "minItems": 2, "maxItems": 3}),
        json!([1]),
        false,
      ),
      (
        "uniqueItems numeric equivalence",
        json!({"type": "array", "uniqueItems": true}),
        json!([1, 1.0]),
        false,
      ),
      (
        "uniqueItems bool vs int distinct",
        json!({"type": "array", "uniqueItems": true}),
        json!([true, 1]),
        true,
      ),
      (
        "contains match",
        json!({"type": "array", "contains": {"type": "integer"}}),
        json!(["a", 2]),
        true,
      ),
      (
        "contains empty fails",
        json!({"type": "array", "contains": {"type": "integer"}}),
        json!([]),
        false,
      ),
      (
        "unicode minLength / maxLength",
        json!({"type": "string", "minLength": 2, "maxLength": 2}),
        json!("你好"),
        true,
      ),
      (
        "pattern match",
        json!({"type": "string", "pattern": "^[a-z]+$"}),
        json!("abc1"),
        false,
      ),
      (
        "numeric bounds draft7",
        json!({"type": "number", "minimum": 0, "maximum": 10, "exclusiveMinimum": 0, "exclusiveMaximum": 10}),
        json!(0),
        false,
      ),
      (
        "numeric bounds draft4 bool",
        json!({"type": "number", "minimum": 0, "exclusiveMinimum": true}),
        json!(0),
        false,
      ),
      (
        "multipleOf float",
        json!({"type": "number", "multipleOf": 0.1}),
        json!(0.3),
        true,
      ),
      (
        "multipleOf float fail",
        json!({"type": "number", "multipleOf": 0.1}),
        json!(0.35),
        false,
      ),
      (
        "allOf",
        json!({"allOf": [{"type": "integer"}, {"minimum": 5}]}),
        json!(4),
        false,
      ),
      (
        "anyOf",
        json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        json!(42),
        true,
      ),
      (
        "oneOf exactly one",
        json!({"oneOf": [{"multipleOf": 2}, {"multipleOf": 3}]}),
        json!(6),
        false,
      ),
      (
        "oneOf single match",
        json!({"oneOf": [{"multipleOf": 2}, {"multipleOf": 3}]}),
        json!(4),
        true,
      ),
      ("not", json!({"not": {"type": "string"}}), json!("hi"), false),
      (
        "if-then-else then branch",
        json!({
          "if": {"properties": {"kind": {"const": "a"}}},
          "then": {"required": ["x"]},
          "else": {"required": ["y"]}
        }),
        json!({"kind": "a", "y": 1}),
        false,
      ),
      (
        "if-then-else else branch",
        json!({
          "if": {"properties": {"kind": {"const": "a"}}},
          "then": {"required": ["x"]},
          "else": {"required": ["y"]}
        }),
        json!({"kind": "b", "y": 1}),
        true,
      ),
    ];

    for (name, schema, value, expected_ok) in cases {
      let actual = validate_json_schema(&schema, &value);
      assert_eq!(actual.is_ok(), expected_ok, "case `{name}` got {actual:?}");
    }
  }

  #[test]
  fn local_refs_and_cycle_depth_guard() {
    let affine_like = json!({
      "$schema": "http://json-schema.org/draft-07/schema#",
      "title": "SummaryOutput",
      "type": "object",
      "required": ["summaryJson"],
      "additionalProperties": false,
      "properties": {
        "summaryJson": { "$ref": "#/definitions/SummaryBody" },
        "note": { "type": ["string", "null"] }
      },
      "definitions": {
        "SummaryBody": {
          "type": "object",
          "required": ["title"],
          "additionalProperties": false,
          "properties": {
            "title": { "type": "string", "minLength": 1 },
            "tags": { "anyOf": [{ "type": "array", "items": { "type": "string" } }, { "type": "null" }] }
          }
        }
      }
    });

    assert!(
      validate_json_schema(
        &affine_like,
        &json!({"summaryJson": {"title": "Weekly", "tags": ["a"]}, "note": null})
      )
      .is_ok()
    );
    let err = validate_json_schema(&affine_like, &json!({"summaryJson": {"title": ""}})).unwrap_err();
    assert!(matches!(err, SchemaValidationError::Validate(ref msg) if msg.contains("/summaryJson/title")));
  }

  #[test]
  fn fail_closed_compile_errors() {
    for (name, schema) in [
      ("external http ref", json!({"$ref": "https://example.com/schema.json"})),
      ("external file ref", json!({"$ref": "file:///etc/passwd"})),
      ("missing local ref", json!({"$ref": "#/definitions/Missing"})),
      (
        "unknown keyword",
        json!({"type": "object", "unevaluatedProperties": false}),
      ),
      ("dynamicRef", json!({"$dynamicRef": "#meta"})),
      ("lookahead regex", json!({"type": "string", "pattern": "(?=abc)a"})),
    ] {
      let err = validate_json_schema(&schema, &json!({})).unwrap_err();
      assert!(
        matches!(err, SchemaValidationError::Compile(_)),
        "case `{name}` expected Compile error, got {err:?}"
      );
    }
  }

  #[test]
  fn validates_backend_provider_config_schemas() {
    use crate::backend::{BackendProvider, backend_provider_config_schema, backend_providers_config_schema};

    let all_schema = backend_providers_config_schema();
    assert!(
      validate_json_schema(
        &all_schema,
        &json!({"type": "openai", "config": {"apiKey": "sk-test", "baseURL": "https://api.openai.com/v1"}})
      )
      .is_ok()
    );
    assert!(validate_json_schema(&all_schema, &json!({"type": "openai", "config": {"apiKey": "   "}})).is_err());

    let openrouter = backend_provider_config_schema(BackendProvider::Openrouter);
    assert!(validate_json_schema(&openrouter, &json!({"apiKey": "secret"})).is_ok());
    assert!(validate_json_schema(&openrouter, &json!({"apiKey": "secret", "baseURL": "file:///tmp"})).is_err());
  }

  #[test]
  fn validates_schemars_draft07_output_schema() {
    use schemars::{JsonSchema, generate::SchemaSettings};

    #[derive(JsonSchema)]
    #[schemars(deny_unknown_fields)]
    #[allow(dead_code)]
    struct ChildItem {
      name: String,
      count: u32,
    }

    #[derive(JsonSchema)]
    #[schemars(deny_unknown_fields)]
    #[allow(dead_code)]
    struct RootOutput {
      item: ChildItem,
      note: Option<String>,
    }

    let generator = SchemaSettings::draft07().into_generator();
    let schema = serde_json::to_value(generator.into_root_schema_for::<RootOutput>()).unwrap();
    assert!(validate_json_schema(&schema, &json!({"item": {"name": "alpha", "count": 3}, "note": null})).is_ok());
    assert!(validate_json_schema(&schema, &json!({"item": {"name": "alpha", "count": 3}, "extra": true})).is_err());
  }

  #[test]
  fn rejects_non_descending_ref_cycles_at_compile_time() {
    for (name, schema) in [
      ("direct self-ref", json!({ "$ref": "#" })),
      ("not self-ref", json!({ "not": { "$ref": "#" } })),
      (
        "branching allOf self-ref",
        json!({ "allOf": [{ "$ref": "#" }, { "$ref": "#" }] }),
      ),
    ] {
      let err = validate_json_schema(&schema, &json!(1)).unwrap_err();
      assert!(
        matches!(err, SchemaValidationError::Compile(ref msg) if msg.contains("cyclic $ref without value descent")),
        "case `{name}` expected Compile cycle error, got {err:?}"
      );
    }
  }

  #[test]
  fn depth_limit_propagates_through_not_if_oneof() {
    let mut deep = json!({});
    for _ in 0..135 {
      deep = json!({ "next": deep });
    }
    let defs = json!({
      "node": {
        "type": "object",
        "properties": {
          "next": { "$ref": "#/definitions/node" }
        }
      }
    });
    for (name, schema) in [
      (
        "not",
        json!({ "definitions": defs, "not": { "$ref": "#/definitions/node" } }),
      ),
      (
        "if-else",
        json!({ "definitions": defs, "if": { "$ref": "#/definitions/node" }, "else": true }),
      ),
      (
        "oneOf",
        json!({ "definitions": defs, "oneOf": [{ "$ref": "#/definitions/node" }, { "type": "object" }] }),
      ),
    ] {
      let err = validate_json_schema(&schema, &deep).unwrap_err();
      assert!(
        matches!(err, SchemaValidationError::Validate(ref msg) if msg.contains("maximum $ref depth")),
        "case `{name}` expected Validate depth error, got {err:?}"
      );
    }
  }

  #[test]
  fn decimal_exact_multiple_of_and_large_integers() {
    for (name, divisor, value, expected_ok) in [
      (
        "8.75000000000001 / 0.25",
        json!(0.25),
        json!(8.75000000000001_f64),
        false,
      ),
      ("1e-20 / 1", json!(1), json!(1e-20_f64), false),
      ("1234567890.5 / 1", json!(1), json!(1234567890.5_f64), false),
      ("12345678.123 / 0.01", json!(0.01), json!(12345678.123_f64), false),
      ("1e308 / 0.5", json!(0.5), json!(1e308_f64), true),
      ("0.3 / 0.1", json!(0.1), json!(0.3_f64), true),
    ] {
      let schema = json!({ "type": "number", "multipleOf": divisor });
      assert_eq!(
        validate_json_schema(&schema, &value).is_ok(),
        expected_ok,
        "case `{name}`"
      );
    }

    let p53: u64 = 9_007_199_254_740_992;
    let p53_plus_1: u64 = 9_007_199_254_740_993;
    let u64_near_max: u64 = u64::MAX - 1;
    assert!(validate_json_schema(&json!({ "const": p53 }), &json!(p53_plus_1)).is_err());
    assert!(validate_json_schema(&json!({ "minimum": p53_plus_1 }), &json!(p53)).is_err());
    assert!(validate_json_schema(&json!({ "maximum": p53 }), &json!(p53_plus_1)).is_err());
    assert!(validate_json_schema(&json!({ "exclusiveMinimum": p53 }), &json!(p53_plus_1)).is_ok());
    assert!(validate_json_schema(&json!({ "const": u64::MAX }), &json!(u64_near_max)).is_err());
    assert!(validate_json_schema(&json!({ "exclusiveMinimum": u64_near_max }), &json!(u64::MAX)).is_ok());

    let unique = json!({ "type": "array", "uniqueItems": true });
    assert!(
      validate_json_schema(
        &unique,
        &json!([9_223_372_036_854_775_807_i64, 9_223_372_036_854_775_808.0_f64])
      )
      .is_ok()
    );
    assert!(
      validate_json_schema(
        &unique,
        &json!([9_223_372_036_854_775_808_u64, 9_223_372_036_854_775_808.0_f64])
      )
      .is_err()
    );
  }

  #[test]
  fn unreferenced_definitions_and_orphan_exclusive_fail_closed() {
    for (name, schema) in [
      (
        "unused bad type in definitions",
        json!({ "type": "object", "definitions": { "unused": { "type": "bogus" } } }),
      ),
      (
        "unused external ref in $defs",
        json!({ "type": "object", "$defs": { "unused": { "$ref": "https://example.com/x" } } }),
      ),
      (
        "orphan bool exclusiveMinimum",
        json!({ "type": "number", "exclusiveMinimum": true }),
      ),
      (
        "orphan bool exclusiveMaximum",
        json!({ "type": "number", "exclusiveMaximum": true }),
      ),
    ] {
      let err = validate_json_schema(&schema, &json!({})).unwrap_err();
      assert!(
        matches!(err, SchemaValidationError::Compile(_)),
        "case `{name}` expected Compile error, got {err:?}"
      );
    }
  }

  #[test]
  fn decimal_cmp_abs_near_u128_max_and_f32_max() {
    let f32_max = f64::from(f32::MAX);
    // 3.5e38 vs 2^127 (170141183460469231731687303715884105728.0)
    let two_pow_127 = 170141183460469231731687303715884105728.0_f64;
    assert!(validate_json_schema(&json!({ "minimum": two_pow_127 }), &json!(3.5e38_f64)).is_ok());
    assert!(validate_json_schema(&json!({ "maximum": two_pow_127 }), &json!(3.5e38_f64)).is_err());

    // maximum: f32::MAX against 5e38
    assert!(validate_json_schema(&json!({ "maximum": f32_max }), &json!(5e38_f64)).is_err());
    assert!(validate_json_schema(&json!({ "maximum": f32_max }), &json!(f32_max)).is_ok());

    // minimum: -f32::MAX against -5e38
    assert!(validate_json_schema(&json!({ "minimum": -f32_max }), &json!(-5e38_f64)).is_err());
    assert!(validate_json_schema(&json!({ "minimum": -f32_max }), &json!(-f32_max)).is_ok());

    // minimum: 5e38 against 2e38
    assert!(validate_json_schema(&json!({ "minimum": 5e38_f64 }), &json!(2e38_f64)).is_err());
    // maximum: 3e38 against 5e38
    assert!(validate_json_schema(&json!({ "maximum": 3e38_f64 }), &json!(5e38_f64)).is_err());
  }

  #[test]
  fn decimal_scientific_notation_above_2_pow_64() {
    assert!(validate_json_schema(&json!({ "type": "number", "multipleOf": 10 }), &json!(1e23_f64)).is_ok());
    assert!(validate_json_schema(&json!({ "type": "number", "multipleOf": 0.5 }), &json!(1e23_f64)).is_ok());

    // 2^63 float and integer remain strictly equal
    let two_pow_63_u64: u64 = 9_223_372_036_854_775_808;
    let two_pow_63_f64: f64 = 9_223_372_036_854_775_808.0;
    assert!(validate_json_schema(&json!({ "const": two_pow_63_u64 }), &json!(two_pow_63_f64)).is_ok());
    assert!(validate_json_schema(&json!({ "const": two_pow_63_f64 }), &json!(two_pow_63_u64)).is_ok());
  }

  #[test]
  fn eval_budget_allows_large_valid_unions_and_rejects_pathological_blowup() {
    // 1a. Two-level 8-way oneOf and anyOf rich-text documents (>= 400 blocks,
    // hitting last branch)
    let inline_branches: Vec<Value> = (0..8)
      .map(|i| {
        json!({
          "type": "object",
          "required": ["inlineKind", "text"],
          "additionalProperties": false,
          "properties": {
            "inlineKind": { "const": format!("inline_{i}") },
            "text": { "type": "string" }
          }
        })
      })
      .collect();

    for combinator in ["oneOf", "anyOf"] {
      let block_branches: Vec<Value> = (0..8)
        .map(|i| {
          json!({
            "type": "object",
            "required": ["blockKind", "children"],
            "additionalProperties": false,
            "properties": {
              "blockKind": { "const": format!("block_{i}") },
              "children": {
                "type": "array",
                "items": { combinator: inline_branches }
              }
            }
          })
        })
        .collect();

      let rich_schema = json!({
        "type": "object",
        "required": ["blocks"],
        "properties": {
          "blocks": {
            "type": "array",
            "items": { combinator: block_branches }
          }
        }
      });

      let blocks: Vec<Value> = (0..420)
        .map(|i| {
          json!({
            "blockKind": "block_7",
            "children": [
              { "inlineKind": "inline_7", "text": format!("seg-{i}-a") },
              { "inlineKind": "inline_7", "text": format!("seg-{i}-b") }
            ]
          })
        })
        .collect();

      assert!(
        validate_json_schema(&rich_schema, &json!({ "blocks": blocks })).is_ok(),
        "large two-level 8-way {combinator} rich-text document should validate"
      );
    }

    // 1b. 15,000 flat 5-field records
    let flat_schema = json!({
      "definitions": {
        "Record": {
          "type": "object",
          "required": ["id", "name", "active", "score", "tag"],
          "additionalProperties": false,
          "properties": {
            "id": { "type": "integer" },
            "name": { "type": "string" },
            "active": { "type": "boolean" },
            "score": { "type": "number" },
            "tag": { "type": "string" }
          }
        }
      },
      "type": "array",
      "items": { "$ref": "#/definitions/Record" }
    });
    let records: Vec<Value> = (0..15_000)
      .map(|i| json!({ "id": i, "name": "row", "active": true, "score": 1.5, "tag": "ok" }))
      .collect();
    assert!(
      validate_json_schema(&flat_schema, &Value::Array(records)).is_ok(),
      "15,000 flat 5-field records should validate"
    );

    // 2. 24-level valid properties.a: allOf[ref, ref] validates linearly with
    //    memoization, while an exceeded evaluation budget still propagates as a
    //    hard error through direct / not / if / oneOf.
    let mut deep_a = json!({});
    for _ in 0..24 {
      deep_a = json!({ "a": deep_a });
    }
    let blowup_defs = json!({
      "node": {
        "type": "object",
        "properties": {
          "a": {
            "allOf": [
              { "$ref": "#/definitions/node" },
              { "$ref": "#/definitions/node" }
            ]
          }
        }
      }
    });
    assert!(
      validate_json_schema(
        &json!({ "definitions": blowup_defs, "$ref": "#/definitions/node" }),
        &deep_a
      )
      .is_ok(),
      "24-level valid properties.a: allOf[ref, ref] should validate linearly with memoization"
    );
    for (name, schema) in [
      (
        "direct",
        json!({ "definitions": blowup_defs, "$ref": "#/definitions/node" }),
      ),
      (
        "not",
        json!({ "definitions": blowup_defs, "not": { "$ref": "#/definitions/node" } }),
      ),
      (
        "if-else",
        json!({ "definitions": blowup_defs, "if": { "$ref": "#/definitions/node" }, "else": true }),
      ),
      (
        "oneOf",
        json!({ "definitions": blowup_defs, "oneOf": [{ "$ref": "#/definitions/node" }, { "type": "object" }] }),
      ),
    ] {
      let compiled = CompiledSchema::compile(&schema).unwrap();
      let err = compiled.validate_with_budget_limit(&deep_a, 16).unwrap_err();
      assert!(
        err.iter().any(|msg| msg.contains("maximum evaluation steps")),
        "case `{name}` expected Validate evaluation steps hard error, got {err:?}"
      );
    }
  }

  #[test]
  fn inheritance_recursive_tree_allof_parent_first_validates_linearly() {
    let mut node_branches: Vec<Value> = (0..7)
      .map(|i| {
        json!({
          "allOf": [
            { "$ref": "#/definitions/Base" },
            { "properties": { "type": { "const": format!("kind_{i}") } } }
          ]
        })
      })
      .collect();
    node_branches.push(json!({
      "type": "object",
      "required": ["type", "value"],
      "properties": {
        "type": { "const": "leaf" },
        "value": { "type": "string" }
      }
    }));

    let schema = json!({
      "definitions": {
        "Base": {
          "type": "object",
          "required": ["type", "children"],
          "properties": {
            "children": {
              "type": "array",
              "items": { "$ref": "#/definitions/Node" }
            }
          }
        },
        "Node": {
          "anyOf": node_branches
        }
      },
      "$ref": "#/definitions/Node"
    });

    fn build_tree(depth: usize, branching: usize, rotate: bool) -> Value {
      if depth == 0 {
        return json!({ "type": "leaf", "value": "x" });
      }
      let kind = if rotate {
        format!("kind_{}", depth % 7)
      } else {
        "kind_6".to_string()
      };
      let children: Vec<Value> = (0..branching)
        .map(|_| build_tree(depth - 1, branching, rotate))
        .collect();
      json!({ "type": kind, "children": children })
    }

    for (depth, branching, rotate) in [(4, 2, false), (4, 3, false), (5, 2, false), (6, 2, false), (6, 2, true)] {
      let doc = build_tree(depth, branching, rotate);
      assert!(
        validate_json_schema(&schema, &doc).is_ok(),
        "valid inheritance tree ({depth}x{branching}, rotate={rotate}) should validate"
      );
    }

    let invalid = json!({
      "type": "kind_6",
      "children": [
        { "type": "unknown_kind", "children": [] }
      ]
    });
    assert!(
      validate_json_schema(&schema, &invalid).is_err(),
      "invalid node type must be rejected"
    );
  }

  #[test]
  fn nested_object_discriminator_three_level_union_validates() {
    for combinator in ["anyOf", "oneOf"] {
      let level3_branches: Vec<Value> = (0..8)
        .map(|i| {
          json!({
            "type": "object",
            "required": ["meta", "leaf"],
            "properties": {
              "meta": {
                "type": "object",
                "required": ["kind"],
                "properties": { "kind": { "const": format!("l3_{i}") } }
              },
              "leaf": { "type": "string" }
            }
          })
        })
        .collect();

      let level2_branches: Vec<Value> = (0..8)
        .map(|i| {
          json!({
            "type": "object",
            "required": ["children", "meta"],
            "properties": {
              "children": {
                "type": "array",
                "items": { "$ref": "#/definitions/Level3" }
              },
              "meta": {
                "type": "object",
                "required": ["kind"],
                "properties": { "kind": { "const": format!("l2_{i}") } }
              }
            }
          })
        })
        .collect();

      let level1_branches: Vec<Value> = (0..8)
        .map(|i| {
          json!({
            "type": "object",
            "required": ["children", "meta"],
            "properties": {
              "children": {
                "type": "array",
                "items": { "$ref": "#/definitions/Level2" }
              },
              "meta": {
                "type": "object",
                "required": ["kind"],
                "properties": { "kind": { "const": format!("l1_{i}") } }
              }
            }
          })
        })
        .collect();

      let schema = json!({
        "definitions": {
          "Level3": { combinator: level3_branches },
          "Level2": { combinator: level2_branches },
          "Level1": { combinator: level1_branches }
        },
        "type": "array",
        "items": { "$ref": "#/definitions/Level1" }
      });

      let valid_items: Vec<Value> = (0..100)
        .map(|i| {
          json!({
            "meta": { "kind": "l1_7" },
            "children": [
              {
                "meta": { "kind": "l2_7" },
                "children": [
                  { "meta": { "kind": "l3_7" }, "leaf": format!("v-{i}-a") },
                  { "meta": { "kind": "l3_7" }, "leaf": format!("v-{i}-b") }
                ]
              },
              {
                "meta": { "kind": "l2_7" },
                "children": [
                  { "meta": { "kind": "l3_7" }, "leaf": format!("v-{i}-c") },
                  { "meta": { "kind": "l3_7" }, "leaf": format!("v-{i}-d") }
                ]
              }
            ]
          })
        })
        .collect();

      assert!(
        validate_json_schema(&schema, &Value::Array(valid_items)).is_ok(),
        "100-item 3-level nested-object-discriminator {combinator} should validate"
      );

      let invalid_items = json!([{
        "meta": { "kind": "l1_7" },
        "children": [{
          "meta": { "kind": "l2_7" },
          "children": [{
            "meta": { "kind": "l3_invalid" },
            "leaf": "bad"
          }]
        }]
      }]);
      assert!(
        validate_json_schema(&schema, &invalid_items).is_err(),
        "invalid nested discriminator in {combinator} must be rejected"
      );
    }
  }

  #[test]
  fn memoization_preserves_ref_depth_limit_and_budget_hard_errors() {
    // 1. Shallow cache hit (matched=true) must NOT bypass MAX_REF_DEPTH (128)
    //    when the same (node, value) is later reached via a deeper $ref chain.
    let mut defs = serde_json::Map::new();
    defs.insert(
      "Node".to_string(),
      json!({
        "type": "object",
        "properties": {
          "next": { "$ref": "#/definitions/Node" }
        }
      }),
    );
    // Build a 126-step acyclic $ref chain: d0 -> d1 -> ... -> d125 -> Node
    for i in 0..126 {
      let target = if i == 125 {
        "#/definitions/Node".to_string()
      } else {
        format!("#/definitions/d{}", i + 1)
      };
      defs.insert(format!("d{i}"), json!({ "$ref": target }));
    }
    let shallow_then_deep = json!({
      "definitions": defs,
      "type": "object",
      "allOf": [
        { "properties": { "target": { "$ref": "#/definitions/Node" } } },
        { "properties": { "target": { "$ref": "#/definitions/d0" } } }
      ]
    });
    // target has 3 nested `next` hops (rel_ref_depth = 3), so at depth 126 it
    // reaches 129 > MAX_REF_DEPTH (128) and must fail even after shallow cache
    // hit.
    let doc = json!({
      "target": { "next": { "next": { "next": {} } } }
    });
    let err = validate_json_schema(&shallow_then_deep, &doc).unwrap_err();
    assert!(
      matches!(err, SchemaValidationError::Validate(ref msg) if msg.contains("maximum $ref depth (128) exceeded")),
      "expected MAX_REF_DEPTH hard error after shallow cache hit, got {err:?}"
    );

    // 2. 24-level valid properties.a: allOf[ref, ref] validates linearly
    //    (Ok(())).
    let mut deep_a = json!({});
    for _ in 0..24 {
      deep_a = json!({ "a": deep_a });
    }
    let linear_defs = json!({
      "node": {
        "type": "object",
        "properties": {
          "a": {
            "allOf": [
              { "$ref": "#/definitions/node" },
              { "$ref": "#/definitions/node" }
            ]
          }
        }
      }
    });
    assert!(
      validate_json_schema(
        &json!({ "definitions": linear_defs, "$ref": "#/definitions/node" }),
        &deep_a
      )
      .is_ok()
    );

    // 3. Budget limit hard error propagates fail-closed through direct / not /
    //    if-else / oneOf / anyOf / contains.
    for (name, schema, instance) in [
      (
        "direct",
        json!({ "definitions": linear_defs, "$ref": "#/definitions/node" }),
        deep_a.clone(),
      ),
      (
        "not",
        json!({ "definitions": linear_defs, "not": { "$ref": "#/definitions/node" } }),
        deep_a.clone(),
      ),
      (
        "if-else",
        json!({ "definitions": linear_defs, "if": { "$ref": "#/definitions/node" }, "else": true }),
        deep_a.clone(),
      ),
      (
        "oneOf",
        json!({ "definitions": linear_defs, "oneOf": [{ "$ref": "#/definitions/node" }, { "type": "object" }] }),
        deep_a.clone(),
      ),
      (
        "anyOf",
        json!({ "definitions": linear_defs, "anyOf": [{ "$ref": "#/definitions/node" }, { "type": "object" }] }),
        deep_a.clone(),
      ),
      (
        "contains",
        json!({ "definitions": linear_defs, "type": "array", "contains": { "$ref": "#/definitions/node" } }),
        json!([deep_a]),
      ),
    ] {
      let compiled = CompiledSchema::compile(&schema).unwrap();
      let err = compiled.validate_with_budget_limit(&instance, 16).unwrap_err();
      assert!(
        err
          .iter()
          .any(|msg| msg.contains("maximum evaluation steps (16) exceeded")),
        "case `{name}` expected budget hard error, got {err:?}"
      );
    }

    // 4. Collect mode after a FailFast matched=false cache hit still collects
    //    full error paths and counts without short-circuiting.
    let strict_def = json!({
      "type": "object",
      "required": ["a", "b"],
      "properties": {
        "a": { "type": "integer" },
        "b": { "type": "string" }
      }
    });
    let collect_after_failfast = json!({
      "definitions": { "Strict": strict_def },
      "allOf": [
        { "not": { "$ref": "#/definitions/Strict" } },
        { "$ref": "#/definitions/Strict" }
      ]
    });
    let bad_obj = json!({ "a": "wrong", "b": 42 });
    let direct_errs = CompiledSchema::compile(&strict_def)
      .unwrap()
      .validate(&bad_obj)
      .unwrap_err();
    let memo_errs = CompiledSchema::compile(&collect_after_failfast)
      .unwrap()
      .validate(&bad_obj)
      .unwrap_err();
    assert_eq!(
      direct_errs.len(),
      2,
      "expected 2 errors in direct Collect mode: {direct_errs:?}"
    );
    assert_eq!(
      memo_errs, direct_errs,
      "Collect mode must preserve full error paths/counts after FailFast false cache hit"
    );
  }
}
