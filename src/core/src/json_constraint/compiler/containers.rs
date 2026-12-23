//! Objects and arrays: property keys, the visit of a schema's body, finite
//! value sets and references.

use super::*;

impl<'a> Compiler<'a> {
    /// Rejects keywords outside the supported subset (`Keys`).
    pub(super) fn keys(&self, schema: &Value) -> Result<(), SchemaError> {
        if !schema.is_object() {
            return Err(invalid("each schema must be an object"));
        }
        const ALLOWED: &[&str] = &[
            "type",
            "properties",
            "required",
            "additionalProperties",
            "items",
            "minItems",
            "maxItems",
            "enum",
            "const",
            "anyOf",
            "$defs",
            "$ref",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "pattern",
            "format",
            "minLength",
            "maxLength",
        ];
        for (key, value) in schema.members() {
            if !ALLOWED.contains(&key.as_str())
                && !annotation(key)
                && !self.ignore_unknown_keys
                && !(key == "oneOf" && self.discriminated_one_of(schema))
            {
                return Err(invalid(&format!("unsupported keyword: {key}")));
            }
            if matches!(key.as_str(), "title" | "description" | "$schema" | "$comment")
                && !value.is_string()
            {
                return Err(invalid(&format!("{key} must be a string")));
            }
            if key == "anyOf" && (!value.is_array() || value.is_empty()) {
                return Err(invalid("anyOf needs at least one branch"));
            }
        }
        Ok(())
    }

    /// The rule of a schema, compiled once per address; an empty schema
    /// becomes a rule without alternatives (`Visit`).
    pub(super) fn visit(&mut self, schema: &Value, depth: usize) -> Result<u32, SchemaError> {
        let key = address(schema);
        if let Some(&id) = self.compiled.get(&key) {
            return Ok(id);
        }
        let id = self.new_rule(vec![])?;
        self.compiled.insert(key, id);
        match self.visit_body(schema, depth) {
            Ok(body) => self.grammar.rules[id as usize] = vec![vec![body]],
            Err(SchemaError::Empty(_)) => self.grammar.rules[id as usize] = vec![],
            Err(error) => return Err(error),
        }
        Ok(id)
    }

    pub(super) fn count_strings(&mut self, value: &str) -> Result<(), SchemaError> {
        self.string_characters += count_characters(value);
        if self.string_characters > 120_000 {
            return Err(invalid(
                "property/definition names and enum/const strings exceed 120000 characters",
            ));
        }
        Ok(())
    }

    pub(super) fn count_value_strings(&mut self, value: &Value) -> Result<(), SchemaError> {
        match value {
            Value::String(text) => self.count_strings(text),
            Value::Array(items) => items.iter().try_for_each(|item| self.count_value_strings(item)),
            Value::Object(members) => members.iter().try_for_each(|(name, item)| {
                self.count_strings(name)?;
                self.count_value_strings(item)
            }),
            _ => Ok(()),
        }
    }

    pub(super) fn visit_body(&mut self, schema: &Value, depth: usize) -> Result<u32, SchemaError> {
        if !schema.is_object() {
            return Err(invalid("each schema must be an object"));
        }
        if depth > MAX_DEPTH {
            return Err(invalid("maximum schema depth is 16"));
        }
        self.keys(schema)?;
        if let Some(defs) = schema.find("$defs") {
            if !defs.is_object() {
                return Err(invalid("$defs must be an object"));
            }
            for (name, value) in defs.members() {
                self.count_strings(name)?;
                self.visit(value, depth)?;
            }
        }
        // A discriminated oneOf is its anyOf; `keys` refused any other oneOf
        // unless unknown keys are ignored.
        if self.discriminated_one_of(schema) {
            let mut any = without(schema, &["oneOf", "$defs"]);
            any.set("anyOf", schema.find("oneOf").cloned().unwrap_or_default());
            let stored = self.store(any)?;
            return self.visit(&stored, depth);
        }
        if let Some(reference) = schema.find("$ref") {
            let siblings = constraints(&without(schema, &["$ref", "$defs"]));
            let target = self.reference(reference)?;
            if siblings.is_empty() {
                return self.visit(target, depth);
            }
            let conjoined = self.conjoin(target, &siblings, 0)?;
            let stored = self.store(conjoined)?;
            return self.visit(&stored, depth);
        }
        if let Some(any) = schema.find("anyOf") {
            if !any.is_array() || any.is_empty() {
                return Err(invalid("anyOf needs at least one branch"));
            }
            let siblings = constraints(&without(schema, &["anyOf", "$defs"]));
            let mut branches = Vec::new();
            for value in any.items() {
                let branch = if siblings.is_empty() {
                    self.visit(value, depth + 1)
                } else {
                    // The shared properties come first, as the schema
                    // declares them.
                    match self.conjoin(&siblings, value, 0) {
                        Ok(conjoined) => {
                            let stored = self.store(conjoined)?;
                            self.visit(&stored, depth + 1)
                        }
                        Err(error) => Err(error),
                    }
                };
                match branch {
                    Ok(branch) => branches.push(branch),
                    Err(SchemaError::Empty(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            return self.alt(branches);
        }
        if let Some(typed) = self.value_typed(schema)? {
            return self.visit(&typed, depth);
        }
        let ty = schema.find("type");
        // An unconstrained leaf is a valid schema, not a reason to discard
        // the requirements on its containing array or object.
        if ty.is_none() && self.open_objects && constraints(schema).is_empty() {
            return self.generic_value(MAX_DEPTH - depth);
        }
        let mut types: Vec<String> = Vec::new();
        match ty {
            Some(Value::String(name)) => types.push(name.clone()),
            Some(Value::Array(items)) if !items.is_empty() => {
                // Like llama.cpp, each listed type contributes an
                // alternative. Names are validated here so malformed arrays
                // cannot grow the union beyond 7 types.
                const NAMES: [&str; 7] =
                    ["object", "array", "string", "integer", "number", "boolean", "null"];
                for value in items {
                    let Value::String(name) = value else {
                        return Err(invalid("type members must be strings"));
                    };
                    if !NAMES.contains(&name.as_str()) {
                        return Err(invalid("unsupported or missing type"));
                    }
                    if types.contains(name) {
                        return Err(invalid("type members must be unique"));
                    }
                    types.push(name.clone());
                }
            }
            _ => {
                return Err(invalid("type must be a string or nonempty type array"));
            }
        }
        let has = |name: &str| types.iter().any(|t| t == name);
        let (object, array) = (has("object"), has("array"));
        for (key, _) in schema.members() {
            let key = key.as_str();
            if matches!(key, "properties" | "required" | "additionalProperties") && !object {
                return Err(invalid("object keyword on a non-object schema"));
            }
            if matches!(key, "items" | "minItems" | "maxItems") && !array {
                return Err(invalid("array keyword on a non-array schema"));
            }
            if matches!(
                key,
                "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf"
            ) && !has("integer")
                && !has("number")
            {
                return Err(invalid("numeric constraint on a non-numeric schema"));
            }
            if matches!(key, "pattern" | "format" | "minLength" | "maxLength")
                && !has("string")
                && !(self.ignore_unknown_keys && key == "format")
            {
                return Err(invalid("string constraint on a non-string schema"));
            }
        }
        if schema.contains("enum") || schema.contains("const") {
            return self.finite_values(schema, depth, &types);
        }
        let mut alternatives = Vec::new();
        for name in &types {
            match self.type_alternative(schema, depth, name) {
                Ok(alternative) => alternatives.push(alternative),
                // An impossible type branch must not discard the other
                // alternatives.
                Err(SchemaError::Empty(_)) => {}
                Err(error) => return Err(error),
            }
        }
        self.alt(alternatives)
    }

    /// The values of one listed `type` under the schema's other keywords.
    fn type_alternative(
        &mut self,
        schema: &Value,
        depth: usize,
        name: &str,
    ) -> Result<u32, SchemaError> {
        Ok(match name {
            "object" => self.object(schema, depth)?,
            "array" => self.array(schema, depth)?,
            "integer" if schema.contains("multipleOf") => {
                self.lexeme(JsonSchemaLexeme::number(schema, true)?)
            }
            "number"
                if ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"]
                    .iter()
                    .any(|key| schema.contains(key)) =>
            {
                self.lexeme(JsonSchemaLexeme::number(schema, false)?)
            }
            "string"
                if ["pattern", "format", "minLength", "maxLength"]
                    .iter()
                    .any(|key| schema.contains(key)) =>
            {
                let predicate = self.string_predicate(schema);
                self.string_value(&predicate, depth == 1)?
            }
            "integer" => self.integer_bounds(schema)?,
            other => self.primitive(other, depth == 1)?,
        })
    }

    /// The choices of an `enum` or `const` that satisfy the rest of the
    /// schema. The whole underlying schema is still validated, even where
    /// the finite choices would hide malformed properties or predicates.
    pub(super) fn finite_values(
        &mut self,
        schema: &Value,
        depth: usize,
        types: &[String],
    ) -> Result<u32, SchemaError> {
        let base = self.store(without(schema, &["enum", "const", "$defs"]))?;
        self.visit(&base, depth)?;
        let values: Vec<Value> = match schema.find("enum") {
            Some(enumeration) => {
                if !enumeration.is_array() || enumeration.is_empty() {
                    return Err(invalid("enum must be a nonempty array"));
                }
                enumeration.items().to_vec()
            }
            None => schema.find("const").cloned().into_iter().collect(),
        };
        self.enum_values += values.len();
        if self.enum_values > 1000 {
            return Err(invalid("maximum enum/const value count is 1000"));
        }
        let mut choices = Vec::new();
        let mut enum_characters = 0;
        for value in &values {
            self.count_value_strings(value)?;
            if !types.iter().any(|t| matches_type(value, t)) {
                return Err(invalid("enum/const value does not match its type"));
            }
            if let Value::String(text) = value {
                enum_characters += count_characters(text);
                if values.len() > 250 && enum_characters > 15000 {
                    return Err(invalid(
                        "an enum with more than 250 entries is limited to 15000 string characters",
                    ));
                }
            }
            if let Some(constant) = schema.find("const")
                && !equal_value(value, constant)
            {
                continue;
            }
            match self.value_for(&base, value, 0) {
                Ok(Some(canonical)) => choices.push(self.value_literal(&canonical, depth == 1)?),
                Ok(None) | Err(SchemaError::Empty(_)) => {}
                Err(error) => return Err(error),
            }
        }
        if choices.is_empty() {
            return Err(SchemaError::empty(
                "JSON Schema: enum/const has no value satisfying its constraints",
            ));
        }
        self.alt(choices)
    }

    /// Resolves a local JSON pointer (`Reference`).
    pub(super) fn reference(&self, reference: &Value) -> Result<&'a Value, SchemaError> {
        resolve_reference(self.schema, reference)
    }

    pub(super) fn object(&mut self, schema: &Value, depth: usize) -> Result<u32, SchemaError> {
        let properties = schema.find("properties").unwrap_or(&EMPTY_OBJECT);
        let additional = schema.find("additionalProperties");
        // As in llama.cpp `common/json-schema.cpp`, an object declaring
        // properties without additionalProperties stays closed, nested tool
        // values included. Otherwise a misspelled key can become an
        // unbounded string.
        let closed = closed_properties(schema, self.ignore_unknown_keys)
            || ((self.open_objects || self.open_response_objects)
                && additional.is_none()
                && schema.find("properties").is_some()
                && !(self.ignore_unknown_keys && admits_extra_properties(schema)));
        if !properties.is_object()
            || additional.is_some_and(|additional| !additional.is_bool() && !additional.is_object())
        {
            return Err(invalid("invalid object properties or additionalProperties"));
        }
        if !closed && !self.open_objects && !self.open_response_objects {
            return Err(invalid("objects require properties and additionalProperties: false"));
        }
        // The root object of keyword arguments has no braces and `=` after
        // each name.
        let keywords = self.values.keyword_root && depth == 0;
        if keywords && !closed {
            return Err(invalid("keyword arguments need a closed parameter object"));
        }
        let assign = if keywords { b'=' } else { b':' };
        self.properties += properties.len();
        if self.properties > 5000 {
            return Err(invalid("maximum property count is 5000"));
        }
        let mut required: BTreeSet<&str> = BTreeSet::new();
        if let Some(fields) = schema.find("required") {
            if !fields.is_array() {
                return Err(invalid("required must be an array"));
            }
            for field in fields.items() {
                if !field.is_string()
                    || !properties.contains(field.str())
                    || !required.insert(field.str())
                {
                    return Err(invalid("required contains an unknown or duplicate property"));
                }
            }
        }
        if self.strict && required.len() != properties.len() {
            return Err(invalid(
                "strict schemas require every property (use null for optional values)",
            ));
        }
        // Two suffix states represent whether a comma is needed. Optional
        // fields keep schema order without enumerating every subset.
        let mut suffix = [self.seq(vec![])?, self.seq(vec![])?];
        if !closed {
            // Open objects as llama.cpp `common/json-schema-to-grammar.cpp`
            // at e358d591: declared fields keep their schemas and extra keys
            // may follow them. The wildcard excludes declared names, so an
            // extra, wrongly typed duplicate cannot overwrite a validated
            // field; it matches decoded Unicode, so escapes cannot bypass it.
            let key = if self.values.bare_keys {
                let declared = properties.members().iter().map(|(name, _)| name.clone()).collect();
                self.bare_key(&declared)?
            } else if properties.is_empty() {
                self.key
            } else {
                let predicate = Value::object().with("pattern", exclude_names(properties, ""));
                self.string_value(&predicate, false)?
            };
            let value = match additional {
                Some(extra)
                    if extra.is_object()
                        && !(self.ignore_unknown_keys && admits_extra_properties(schema)) =>
                {
                    self.visit(extra, depth + 1)?
                }
                _ => self.generic_value(MAX_DEPTH - depth)?,
            };
            let member = self.seq(vec![key, self.ws, byte(assign), self.ws, value])?;
            let more = self.seq(vec![self.ws, byte(b','), self.ws, member])?;
            let tail = self.repeat(more)?;
            let first = self.seq(vec![member, tail])?;
            suffix = [self.optional(first)?, tail];
        }
        let mut members = Vec::new();
        let mut names = Vec::new();
        let mut required_at = Vec::new();
        for (key, value) in self.members(properties) {
            self.count_strings(key)?;
            if required.contains(key) {
                required_at.push(members.len());
            }
            if keywords && !is_identifier(key) {
                return Err(invalid("property name cannot be written as a keyword argument"));
            }
            names.push(key);
            let name = self.key_literal(key, keywords)?;
            let ws = if keywords { self.seq(vec![])? } else { self.ws };
            let body = self.visit(value, depth + 1)?;
            members.push(self.seq(vec![name, ws, byte(assign), ws, body])?);
        }
        if self.values.any_order_root && depth == 0 && closed && !keywords {
            let inner = self.any_order_members(&members, &names, &required)?;
            return self.braces(inner, keywords);
        }
        self.object_members(&members, &required_at, suffix, keywords)
    }

    /// A closed object's members in any order, each at most once, the
    /// required ones all present (`AnyOrderMembers`): one member, then the
    /// others each after a comma. Up to 10 members the subsets are rules
    /// shared by every first member; wider objects use request-local
    /// argument sets (one without each first member).
    fn any_order_members(
        &mut self,
        members: &[u32],
        names: &[&str],
        required: &BTreeSet<&str>,
    ) -> Result<u32, SchemaError> {
        let n = members.len();
        let mut later = Vec::with_capacity(n);
        for (&name, &member) in names.iter().zip(members) {
            later.push((name.to_owned(), self.seq(vec![self.ws, byte(b','), self.ws, member])?));
        }
        let mut choices: Rule = Vec::new();
        if required.is_empty() {
            choices.push(Vec::new());
        }
        if n > 10 {
            for (i, &member) in members.iter().enumerate() {
                let mut rest = later.clone();
                rest.remove(i);
                let needed: BTreeSet<String> = required
                    .iter()
                    .filter(|&&name| name != names[i])
                    .map(|&name| name.to_owned())
                    .collect();
                choices.push(vec![member, self.arguments(&rest, &needed, &BTreeSet::new())?]);
            }
            return self.new_rule(choices);
        }
        let needed = names
            .iter()
            .enumerate()
            .filter(|(_, name)| required.contains(*name))
            .fold(0_u32, |mask, (i, _)| mask | (1 << i));
        let requirements = BTreeSet::from([needed]);
        let mut suffixes = BTreeMap::new();
        for (i, &member) in members.iter().enumerate() {
            choices.push(vec![
                member,
                self.native_suffix(&later, &requirements, 1 << i, &mut suffixes)?,
            ]);
        }
        self.new_rule(choices)
    }

    /// The members of an object after its `{`, then `suffix`: index 0 of a
    /// pair starts the object, index 1 follows a member and needs a comma.
    /// Optional members keep schema order without enumerating every subset.
    #[allow(clippy::needless_range_loop)] // `comma` selects one state in several tables
    fn object_members(
        &mut self,
        members: &[u32],
        required_at: &[usize],
        suffix: [u32; 2],
        keywords: bool,
    ) -> Result<u32, SchemaError> {
        type Next = [u32; 2];
        let ws = self.ws;
        let step = |comma: usize, member: u32, next: u32| -> Sequence {
            let mut sequence = if comma != 0 { vec![ws, byte(b','), ws] } else { Vec::new() };
            sequence.extend([member, next]);
            sequence
        };
        let is_required = |p: usize| required_at.binary_search(&p).is_ok();
        // after[p]: members from p onwards in schema order, then extra keys.
        let mut after: Vec<Next> = vec![[0; 2]; members.len() + 1];
        after[members.len()] = suffix;
        for p in (0..members.len()).rev() {
            for comma in 0..2 {
                let mut rule: Rule = vec![step(comma, members[p], after[p + 1][1])];
                if !is_required(p) {
                    rule.push(vec![after[p + 1][comma]]);
                }
                after[p][comma] = self.new_rule(rule)?;
            }
        }
        // llama.cpp `common/json-schema-to-grammar.cpp` `_build_object_rule`
        // writes required properties first, then optional ones in schema
        // order. Both orders are accepted. They differ only when optional
        // "early" members precede the last required one: after every
        // required member, one of those selects llama.cpp's order. Each
        // choice depends on the next key, so a value is never matched twice
        // and the rules stay linear in the member count.
        let last = required_at.last().copied().unwrap_or(0);
        if required_at.is_empty() || last + 1 == required_at.len() {
            return self.braces(after[0][0], keywords);
        }
        let early: Vec<usize> = (0..last).filter(|&p| !is_required(p)).collect();
        // any_early[j]: early members from j onwards in order, then the
        // members after `last`; some_early[j] reads at least one early member.
        let mut any_early: Vec<Next> = vec![[0; 2]; early.len() + 1];
        let mut some_early: Vec<Next> = vec![[0; 2]; early.len()];
        any_early[early.len()] = after[last + 1];
        for j in (0..early.len()).rev() {
            for comma in 0..2 {
                let read = step(comma, members[early[j]], any_early[j + 1][1]);
                any_early[j][comma] =
                    self.new_rule(vec![read.clone(), vec![any_early[j + 1][comma]]])?;
                let mut rule: Rule = vec![read];
                if j + 1 < early.len() {
                    rule.push(vec![some_early[j + 1][comma]]);
                }
                some_early[j][comma] = self.new_rule(rule)?;
            }
        }
        // spine: the required members read so far, with no optional member
        // yet.
        let mut spine: Next = [0; 2];
        for comma in 0..2 {
            spine[comma] =
                self.new_rule(vec![vec![after[last + 1][comma]], vec![some_early[0][comma]]])?;
        }
        for i in (0..required_at.len()).rev() {
            // Optional members between the previous required member and this
            // one continue in schema order once at least one of them is read.
            let begin = if i == 0 { 0 } else { required_at[i - 1] + 1 };
            let end = required_at[i];
            let mut block: Vec<Next> = vec![[0; 2]; end - begin];
            for q in (begin..end).rev() {
                for comma in 0..2 {
                    let mut rule: Rule = vec![step(comma, members[q], after[q + 1][1])];
                    if q + 1 < end {
                        rule.push(vec![block[q + 1 - begin][comma]]);
                    }
                    block[q - begin][comma] = self.new_rule(rule)?;
                }
            }
            let mut next: Next = [0; 2];
            for comma in 0..2 {
                let mut rule: Rule = vec![step(comma, members[end], spine[1])];
                if begin < end {
                    rule.push(vec![block[0][comma]]);
                }
                next[comma] = self.new_rule(rule)?;
            }
            spine = next;
        }
        self.braces(spine[0], keywords)
    }

    /// An object's members in braces, or bare as keyword arguments.
    fn braces(&mut self, inner: u32, keywords: bool) -> Result<u32, SchemaError> {
        if keywords {
            return self.seq(vec![inner]);
        }
        self.seq(vec![byte(b'{'), self.ws, inner, self.ws, byte(b'}')])
    }

    pub(super) fn array(&mut self, schema: &Value, depth: usize) -> Result<u32, SchemaError> {
        // Best effort reads a missing items schema as any value, like
        // `items: {}`: one untyped array must not drop the rest of a tool's
        // arguments.
        let items = match schema.find("items") {
            Some(items) => items,
            None if self.ignore_unknown_keys => &EMPTY_OBJECT,
            None => return Err(invalid("arrays require an items schema")),
        };
        let bound = |name: &str, fallback: usize| -> Result<usize, SchemaError> {
            let Some(value) = schema.find(name) else {
                return Ok(fallback);
            };
            let number = value.as_double(0.0);
            if !value.is_number()
                || number < 0.0
                || number > f64::from(u32::MAX)
                || number.floor() != number
            {
                return Err(invalid("array bounds must be nonnegative 32-bit integers"));
            }
            Ok(value.as_size(0))
        };
        let minimum = bound("minItems", 0)?;
        let maximum = bound("maxItems", u32::MAX as usize)?;
        if minimum > maximum {
            return Err(SchemaError::empty("JSON Schema: minItems exceeds maxItems"));
        }
        let item = self.visit(items, depth + 1)?;
        if maximum == 0 {
            return self.seq(vec![byte(b'['), self.ws, byte(b']')]);
        }
        let additional = self.seq(vec![self.ws, byte(b','), self.ws, item])?;
        let required = minimum.saturating_sub(1);
        let tail = if schema.contains("maxItems") {
            self.at_most(additional, maximum - required - 1)?
        } else {
            self.repeat(additional)?
        };
        let repeated = self.exact(additional, required)?;
        let mut members = self.seq(vec![item, repeated, tail])?;
        if minimum == 0 {
            members = self.optional(members)?;
        }
        self.seq(vec![byte(b'['), self.ws, members, self.ws, byte(b']')])
    }
}
