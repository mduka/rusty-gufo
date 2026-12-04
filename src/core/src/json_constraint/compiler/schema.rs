//! A schema's value types, its native form, and the intersection of
//! `allOf`, references and siblings (`conjoin`).

use super::*;

impl<'a> Compiler<'a> {
    /// The JSON value kinds a parameter admits (`ValueTypes`), as llama.cpp
    /// `common/json-schema.cpp` `value_types()`: unions add, untyped schemas
    /// admit all.
    pub(super) fn value_types(&self, schema: &Value) -> ValueTypes {
        self.value_types_at(schema, 0, &mut HashMap::new())
    }

    /// [`Compiler::value_types`] of `schema` reached at `depth`. `memo` holds
    /// the kinds already computed for a union or intersection during one
    /// call, by schema node and depth (`ValueTypeMemo`): within a call the
    /// result is a function of these alone, so a definition that a union or
    /// intersection names many times (or that names itself) is classified
    /// once per depth instead of once per path. The work stays polynomial in
    /// the schema size and every answer, the depth cap's included, is
    /// unchanged.
    fn value_types_at(
        &self,
        schema: &Value,
        depth: usize,
        memo: &mut HashMap<(usize, usize), ValueTypes>,
    ) -> ValueTypes {
        let of = |value: &Value| -> ValueTypes {
            1 << match value {
                Value::String(_) => 0,
                Value::Number(..) => 1,
                Value::Bool(_) => 2,
                Value::Null => 3,
                Value::Array(_) => 4,
                Value::Object(_) => 5,
            }
        };
        if let Value::Bool(admits) = schema {
            return if *admits { ALL_VALUE_TYPES } else { 0 };
        }
        if !schema.is_object() || depth > MAX_DEPTH {
            return ALL_VALUE_TYPES;
        }
        if let Some(reference) = schema.find("$ref") {
            return match self.reference(reference) {
                Ok(target) => self.value_types_at(target, depth + 1, memo),
                Err(_) => ALL_VALUE_TYPES,
            };
        }
        if let Some(value) = schema.find("const") {
            return of(value);
        }
        if let Some(Value::Array(values)) = schema.find("enum") {
            return values.iter().fold(0, |types, value| types | of(value));
        }
        if let Some(ty) = schema.find("type") {
            let mut types = 0;
            let mut add = |name: &Value| {
                if let Value::String(name) = name {
                    let spelling = if name == "integer" { "number" } else { name };
                    for (i, known) in VALUE_TYPE_NAMES.iter().enumerate() {
                        if *known == spelling {
                            types |= 1 << i;
                        }
                    }
                }
            };
            match ty {
                Value::Array(names) => names.iter().for_each(&mut add),
                name => add(name),
            }
            return types;
        }
        let key = (address(schema), depth);
        for name in ["anyOf", "oneOf"] {
            if let Some(Value::Array(choices)) = schema.find(name) {
                if let Some(&types) = memo.get(&key) {
                    return types;
                }
                let types = choices
                    .iter()
                    .fold(0, |types, choice| types | self.value_types_at(choice, depth + 1, memo));
                memo.insert(key, types);
                return types;
            }
        }
        // Untyped schemas imply a kind through their keywords.
        if schema.contains("properties")
            || schema
                .find("additionalProperties")
                .is_some_and(|extra| !matches!(extra, Value::Bool(true)))
        {
            return 1 << 5;
        }
        if let Some(Value::Array(parts)) = schema.find("allOf") {
            if let Some(&types) = memo.get(&key) {
                return types;
            }
            let types = parts.iter().fold(ALL_VALUE_TYPES, |types, part| {
                types & self.value_types_at(part, depth + 1, memo)
            });
            memo.insert(key, types);
            return types;
        }
        if schema.contains("items") || schema.contains("prefixItems") {
            return 1 << 4;
        }
        if schema.contains("pattern")
            || schema.contains("minLength")
            || schema.contains("maxLength")
        {
            return STRING_TYPE;
        }
        ALL_VALUE_TYPES
    }

    /// Whether `node` is an object, or an `anyOf` (or discriminated `oneOf`)
    /// whose every branch is one, as a response format's root must be. Agent
    /// frameworks send one branch per tool, Pydantic a discriminated `oneOf`.
    /// A branch without a type takes the object type of the schema around
    /// it (`inherited`), as `visit` conjoins them. References make the schema
    /// a DAG: `known` memoizes each node, so the walk stays linear in the
    /// schema, not exponential in its depth.
    pub(super) fn object_root<'s>(
        &self,
        node: &'s Value,
        inherited: bool,
        depth: usize,
        known: &mut HashMap<(usize, bool, usize), bool>,
    ) -> Result<bool, SchemaError>
    where
        'a: 's,
    {
        let mut schema = node;
        let mut seen: HashSet<usize> = HashSet::new();
        while schema.is_object() {
            let Some(reference) = schema.find("$ref") else {
                break;
            };
            if !seen.insert(address(schema)) {
                return Err(invalid("root reference cycle"));
            }
            schema = self.reference(reference)?;
        }
        if depth > 16 || !schema.is_object() {
            return Ok(false);
        }
        let key = (address(schema), inherited, depth);
        if let Some(&object) = known.get(&key) {
            return Ok(object);
        }
        let ty = schema.find("type");
        let object = if ty.is_some_and(|ty| !is_object_type(ty)) {
            false
        } else {
            let typed = ty.is_some() || inherited;
            let mut any = schema.find("anyOf");
            if any.is_none()
                && let Some(one) = schema.find("oneOf")
                && self.discriminated(one, typed)
            {
                any = Some(one);
            }
            match any {
                None => typed,
                Some(Value::Array(branches)) if !branches.is_empty() => {
                    let mut all = true;
                    for branch in branches {
                        if !self.object_root(branch, typed, depth + 1, known)? {
                            all = false;
                            break;
                        }
                    }
                    all
                }
                Some(_) => false,
            }
        };
        known.insert(key, object);
        Ok(object)
    }

    /// The schema behind plain references, or `None` when a reference has
    /// sibling constraints, is malformed or cycles (`Resolved`).
    fn resolved<'s>(&self, schema: &'s Value) -> Option<&'s Value>
    where
        'a: 's,
    {
        let mut result = schema;
        let mut seen: HashSet<usize> = HashSet::new();
        while result.is_object() {
            let Some(reference) = result.find("$ref") else {
                break;
            };
            if !seen.insert(address(result))
                || !constraints(&without(result, &["$ref", "$defs"])).is_empty()
            {
                return None;
            }
            result = self.reference(reference).ok()?;
        }
        Some(result)
    }

    /// Whether `choices` is a discriminated union (`Discriminated`): objects
    /// (typeless ones only when `object`) that each require one property
    /// whose `const`/`enum` values no other branch shares, as Pydantic and
    /// one-branch-per-tool frameworks write it. As a `oneOf` it admits
    /// exactly what the same `anyOf` admits: no value can match two
    /// branches.
    pub(super) fn discriminated(&self, choices: &Value, object: bool) -> bool {
        let Value::Array(choices) = choices else {
            return false;
        };
        if choices.is_empty() {
            return false;
        }
        let mut branches = Vec::with_capacity(choices.len());
        for choice in choices {
            let Some(branch) = self.resolved(choice) else {
                return false;
            };
            if !branch.is_object() {
                return false;
            }
            let typed = match branch.find("type") {
                Some(ty) => is_object_type(ty),
                None => object,
            };
            if !typed {
                return false;
            }
            branches.push(branch);
        }
        let Some(Value::Array(names)) = branches[0].find("required") else {
            return false;
        };
        for name in names {
            let Value::String(field) = name else {
                continue;
            };
            let mut tags: Vec<&[Value]> = Vec::with_capacity(branches.len());
            let mut total = 0;
            for branch in &branches {
                let property = branch
                    .find("properties")
                    .filter(|properties| properties.is_object())
                    .and_then(|properties| properties.find(field));
                let (Some(property), Some(Value::Array(required))) =
                    (property, branch.find("required"))
                else {
                    break;
                };
                if !required.iter().any(|required| equal_value(required, name)) {
                    break;
                }
                let Some(schema) = self.resolved(property).filter(|schema| schema.is_object())
                else {
                    break;
                };
                if let Some(value) = schema.find("const") {
                    tags.push(std::slice::from_ref(value));
                } else if let Some(Value::Array(values)) = schema.find("enum")
                    && !values.is_empty()
                {
                    tags.push(values);
                } else {
                    break;
                }
                total += tags[tags.len() - 1].len();
            }
            if tags.len() != branches.len() || total > 1000 {
                continue;
            }
            let disjoint = tags.iter().enumerate().all(|(i, left)| {
                tags[i + 1..]
                    .iter()
                    .all(|right| left.iter().all(|a| right.iter().all(|b| !equal_value(a, b))))
            });
            if disjoint {
                return true;
            }
        }
        false
    }

    /// Whether `schema`'s `oneOf` is a discriminated union
    /// (`DiscriminatedOneOf`).
    pub(super) fn discriminated_one_of(&self, schema: &Value) -> bool {
        schema.find("oneOf").is_some_and(|one| {
            !schema.contains("anyOf")
                && self.discriminated(one, schema.find("type").is_some_and(is_object_type))
        })
    }

    /// A `const` or `enum` without a type with the types of its values, as
    /// JSON Schema allows (`ValueTyped`): a branch per tool often names its
    /// tool `{"const":"t3"}`. Keywords for other types do not apply to those
    /// values and are dropped, so `{"const":5,"minLength":2}` is the number
    /// 5. `None` keeps `schema` as it is.
    pub(super) fn value_typed(&mut self, schema: &Value) -> Result<Option<Rc<Value>>, SchemaError> {
        if !schema.is_object()
            || schema.contains("type")
            || (!schema.contains("const") && !schema.contains("enum"))
        {
            return Ok(None);
        }
        let mut inferred: Vec<&'static str> = Vec::new();
        let mut add = |value: &Value| {
            let name = match value {
                Value::Object(_) => "object",
                Value::Array(_) => "array",
                Value::String(_) => "string",
                Value::Bool(_) => "boolean",
                Value::Number(..) => "number",
                Value::Null => "null",
            };
            if !inferred.contains(&name) {
                inferred.push(name);
            }
        };
        if let Some(value) = schema.find("const") {
            add(value);
        }
        if let Some(Value::Array(values)) = schema.find("enum") {
            values.iter().for_each(&mut add);
        }
        if inferred.is_empty() {
            return Ok(None);
        }
        let has = |name: &str| inferred.contains(&name);
        let mut typed = Value::object();
        for (key, value) in schema.members() {
            let applies = match key.as_str() {
                "properties" | "required" | "additionalProperties" => has("object"),
                "items" | "minItems" | "maxItems" => has("array"),
                "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
                    has("number")
                }
                "pattern" | "format" | "minLength" | "maxLength" => has("string"),
                _ => true,
            };
            if applies {
                typed.append_member(key.clone(), value.clone());
            }
        }
        let ty = match inferred.as_slice() {
            [name] => Value::from(*name),
            names => Value::Array(names.iter().map(|name| Value::from(*name)).collect()),
        };
        typed.set("type", ty);
        self.store(typed).map(Some)
    }

    /// The schema a native parameter follows through `$ref`s whose siblings
    /// only annotate it, or `None` (`NativeSchema`).
    pub(super) fn native_schema(
        &self,
        original: &'a Value,
    ) -> Result<Option<&'a Value>, SchemaError> {
        let mut schema = original;
        let mut ty: Option<&'a Value> = None;
        let mut seen: HashSet<usize> = HashSet::new();
        while let Some(reference) = schema.find("$ref") {
            if !seen.insert(address(schema)) {
                return Ok(None);
            }
            for (key, value) in schema.members() {
                if matches!(key.as_str(), "$ref" | "$defs") || annotation(key) {
                    continue;
                }
                if self.strict {
                    return Ok(None);
                }
                if matches!(key.as_str(), "$id" | "definitions") {
                    continue;
                }
                if key != "type" || ty.is_some_and(|ty| !equal_value(ty, value)) {
                    return Ok(None);
                }
                ty = Some(value);
            }
            schema = self.reference(reference)?;
        }
        if let Some(ty) = ty
            && schema.find("type").is_none_or(|own| !equal_value(ty, own))
        {
            return Ok(None);
        }
        Ok(Some(schema))
    }

    /// The intersection of two schemas (`Conjoin`).
    pub(super) fn conjoin(
        &self,
        left: &Value,
        right: &Value,
        depth: u32,
    ) -> Result<Value, SchemaError> {
        if depth > 64 {
            return Err(invalid("schema intersection exceeds its reference budget"));
        }
        self.conjunctions.set(self.conjunctions.get() + 1);
        if self.conjunctions.get() > MAX_CONJUNCTIONS {
            return Err(invalid("schema intersection exceeds its resource budget"));
        }
        self.keys(left)?;
        self.keys(right)?;
        if let Some(reference) = left.find("$ref") {
            let target = self.reference(reference)?;
            let referenced = self.conjoin(target, &without(left, &["$ref", "$defs"]), depth + 1)?;
            return self.conjoin(&referenced, right, depth + 1);
        }
        if let Some(reference) = right.find("$ref") {
            let target = self.reference(reference)?;
            let referenced =
                self.conjoin(target, &without(right, &["$ref", "$defs"]), depth + 1)?;
            return self.conjoin(left, &referenced, depth + 1);
        }
        if let Some(any) = left.find("anyOf") {
            let mut branches = Value::array();
            let siblings = self.conjoin(&without(left, &["anyOf"]), right, depth + 1)?;
            for branch in any.items() {
                match self.conjoin(&siblings, branch, depth + 1) {
                    Ok(branch) => branches.push(branch),
                    Err(SchemaError::Empty(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            if branches.is_empty() {
                return Err(SchemaError::empty("JSON Schema: schema intersection is empty"));
            }
            let mut result = Value::object();
            result.set("anyOf", branches);
            return Ok(result);
        }
        if right.contains("anyOf") {
            return self.conjoin(right, left, depth + 1);
        }
        if let (Some(format), Some(previous)) = (right.find("format"), left.find("format"))
            && !equal_value(previous, format)
        {
            if !format.is_string() {
                return Err(invalid("format must be a string"));
            }
            let pattern = self.conjoin(
                &without(right, &["format"]),
                &lexeme::format(format.str())?,
                depth + 1,
            )?;
            return self.conjoin(left, &pattern, depth + 1);
        }
        let mut result = left.clone();
        for (key, value) in right.members() {
            let key = key.as_str();
            let Some(previous) = left.find(key).filter(|_| !annotation(key)) else {
                result.set(key, value.clone());
                continue;
            };
            if equal_value(previous, value) {
                continue;
            }
            match key {
                "minimum" | "exclusiveMinimum" | "minLength" | "minItems" | "maximum"
                | "exclusiveMaximum" | "maxLength" | "maxItems" => {
                    if !previous.is_number() || !value.is_number() {
                        return Err(invalid("bounds must be numbers"));
                    }
                    let lower = key.starts_with("min") || key == "exclusiveMinimum";
                    let (a, b) = (previous.as_double(0.0), value.as_double(0.0));
                    result.set(key, if lower { a.max(b) } else { a.min(b) });
                }
                "multipleOf" => result.set(key, lexeme::intersect_multiple_of(previous, value)?),
                "pattern" => {
                    if !previous.is_string() || !value.is_string() {
                        return Err(invalid("pattern must be a string"));
                    }
                    result.set(
                        key,
                        format!(
                            "(?=[\\s\\S]*(?:{}))(?=[\\s\\S]*(?:{}))",
                            previous.str(),
                            value.str()
                        ),
                    );
                }
                "required" => {
                    if !previous.is_array() || !value.is_array() {
                        return Err(invalid("required must be an array"));
                    }
                    for field in value.items() {
                        if !previous.items().iter().any(|old| equal_value(old, field)) {
                            result.member_mut(key).push(field.clone());
                        }
                    }
                }
                "enum" => {
                    if !previous.is_array() || !value.is_array() {
                        return Err(invalid("enum must be an array"));
                    }
                    let mut common = Value::array();
                    for item in previous.items() {
                        if value.items().iter().any(|other| equal_value(item, other)) {
                            common.push(item.clone());
                        }
                    }
                    if common.is_empty() {
                        return Err(SchemaError::empty("JSON Schema: enum intersection is empty"));
                    }
                    result.set(key, common);
                }
                "type" => {
                    let types = |t: &Value| {
                        if t.is_array() { t.items().to_vec() } else { vec![t.clone()] }
                    };
                    let mut common = Value::array();
                    let mut add = |name: Value| {
                        if !common.items().iter().any(|existing| equal_value(existing, &name)) {
                            common.push(name);
                        }
                    };
                    for a in types(previous) {
                        for b in types(value) {
                            if equal_value(&a, &b) {
                                add(a.clone());
                            } else if (a.str() == "number" && b.str() == "integer")
                                || (a.str() == "integer" && b.str() == "number")
                            {
                                add(Value::from("integer"));
                            }
                        }
                    }
                    if common.is_empty() {
                        return Err(SchemaError::empty(
                            "JSON Schema: schema constraints have no common type",
                        ));
                    }
                    let common = if common.len() == 1 { common.items()[0].clone() } else { common };
                    result.set(key, common);
                }
                "items" => result.set(key, self.conjoin(previous, value, depth + 1)?),
                "properties" => {
                    if !previous.is_object() || !value.is_object() {
                        return Err(invalid("properties must be an object"));
                    }
                    let closed = |schema: &Value| {
                        schema.find("additionalProperties").is_some_and(|additional| {
                            additional.is_bool() && !additional.as_bool(true)
                        })
                    };
                    let (left_closed, right_closed) = (closed(left), closed(right));
                    let mut properties = Value::object();
                    for (name, child) in previous.members() {
                        if let Some(other) = value.find(name) {
                            properties.append_member(
                                name.clone(),
                                self.conjoin(child, other, depth + 1)?,
                            );
                        } else if !right_closed {
                            properties.append_member(name.clone(), child.clone());
                        }
                    }
                    if !left_closed {
                        for (name, child) in value.members() {
                            if !previous.contains(name) {
                                properties.append_member(name.clone(), child.clone());
                            }
                        }
                    }
                    result.set(key, properties);
                }
                _ => {
                    if key == "const" {
                        return Err(SchemaError::empty("JSON Schema: const intersection is empty"));
                    }
                    return Err(invalid(&format!("incompatible schema constraints for {key}")));
                }
            }
        }
        if let Some(properties) = result.find("properties") {
            let permits = |schema: &Value, name: &str| {
                let closed = schema.find("additionalProperties");
                let fields = schema.find("properties");
                closed.is_none_or(|closed| !closed.is_bool() || closed.as_bool(false))
                    || fields.is_some_and(|fields| fields.contains(name))
            };
            let mut allowed = Value::object();
            for (name, child) in properties.members() {
                if permits(left, name) && permits(right, name) {
                    allowed.append_member(name.clone(), child.clone());
                }
            }
            result.set("properties", allowed);
        }
        Ok(result)
    }
}

/// Whether `type` names only objects (`IsObjectType`): `"object"` or a
/// non-empty list of it.
fn is_object_type(ty: &Value) -> bool {
    match ty {
        Value::String(name) => name == "object",
        Value::Array(names) => {
            !names.is_empty()
                && names.iter().all(|name| matches!(name, Value::String(name) if name == "object"))
        }
        _ => false,
    }
}
