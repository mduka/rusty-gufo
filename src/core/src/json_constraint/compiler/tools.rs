//! Tool-call grammars: strict and loose tool parameters, plain-text
//! arguments, native suffixes and open parameters, and the finished probes.

use super::*;

impl<'a> Compiler<'a> {
    /// Native parameter tags for a tool's arguments (`ToolParameters`), or
    /// `None` where they cannot represent the schema exactly and the loose
    /// native route takes it (`loose_tool_parameters`). The native envelope and typed parameters
    /// follow llama.cpp `common/parsers/qwen3-coder.cpp` and `deepseek.cpp`
    /// at 6a2743f0: unlike an injected JSON envelope, they keep the syntax
    /// each model's chat template teaches.
    pub(in crate::json_constraint) fn tool_parameters(
        mut self,
        tags: &TaggedArguments,
        best_effort: bool,
    ) -> Result<Option<JsonConstraint>, SchemaError> {
        self.ignore_unknown_keys = best_effort && !self.strict;
        let Some(root) = self.native_schema(self.schema)? else {
            return Ok(None);
        };
        // Object-level unions and finite values take the loose native route.
        if root.member_str("type", "") != "object"
            || root.contains("anyOf")
            || root.contains("const")
            || root.contains("enum")
        {
            return Ok(None);
        }
        let Some(properties) = root.find("properties").filter(|p| p.is_object()) else {
            return Ok(None);
        };
        let open = !self.strict
            && !closed_properties(root, best_effort)
            && (root.contains("additionalProperties")
                || (best_effort && admits_extra_properties(root)));
        // Untyped tags (Qwen's) have no type flag for wildcard parameters:
        // the parser reads unknown names as text, which would turn
        // 1/true/null/[]/{} into strings. JSON keeps their types instead of
        // guessing.
        let qwen = tags.untyped();
        if open && qwen {
            return Ok(None);
        }
        if root.find("additionalProperties").is_some_and(|extra| !extra.is_bool())
            && !(best_effort && admits_extra_properties(root))
        {
            return Ok(None);
        }
        let mut required = BTreeSet::new();
        if let Some(fields) = root.find("required") {
            if !fields.is_array() {
                return Ok(None);
            }
            for field in fields.items() {
                if !field.is_string() || !properties.contains(field.str()) {
                    return Ok(None);
                }
                required.insert(field.str().to_owned());
            }
        }
        let close = tags.value_close.as_str();
        let end_tag = format!("{close}{}", tags.parameter_separator);
        let mut members: Vec<(String, u32)> = Vec::new();
        for (name, original) in properties.members() {
            if name.is_empty() || name.contains(['<', '>', '"', '=', '\r', '\n']) {
                return Ok(None);
            }
            // The loose route handles literal names outside this subset.
            const TRIMMED: [char; 4] = [' ', '\t', '\x0c', '\x0b'];
            if qwen && (name.starts_with(TRIMMED) || name.ends_with(TRIMMED)) {
                return Ok(None);
            }
            // A typeless const/enum takes the types of its values, as in
            // `visit`.
            let native = self.native_schema(original)?;
            let value_typed = match native {
                Some(native) => self.value_typed(native)?,
                None => None,
            };
            let schema = value_typed.as_deref().or(native);
            let typed = schema.filter(|schema| !schema.contains("anyOf")).and_then(|schema| {
                match schema.find("type") {
                    Some(Value::String(ty)) => Some((schema, ty.as_str())),
                    _ => None,
                }
            });
            let Some((schema, ty)) = typed else {
                // Strict unions take the loose native route. Agent
                // harnesses routinely declare unions: switching
                // the request to a JSON envelope contradicts the chat
                // template and the native calls in history, so long
                // conversations mix both syntaxes. As llama.cpp's
                // qwen3-coder parser at 46ca246de does, a union admitting
                // strings is raw text, and the HTTP parser tries its typed
                // alternatives first.
                if self.strict {
                    return Ok(None);
                }
                let types = self.value_types(original);
                if types == 0 {
                    return Ok(None);
                }
                let text = types & STRING_TYPE != 0;
                let mut typed = 0;
                if !text || !qwen {
                    typed = if self.probe(original)? {
                        self.visit(original, 1)?
                    } else {
                        self.generic_value(MAX_DEPTH)?
                    };
                }
                let raw = self.lexeme(JsonSchemaLexeme::raw_string(&Value::object(), close)?);
                let raw = self.optional(raw)?;
                let value = self.tagged_value(tags, name, text, raw, typed, types)?;
                let end = self.literal(end_tag.as_bytes())?;
                members.push((name.clone(), self.seq(vec![value, end])?));
                continue;
            };
            let string = ty == "string";
            let value = if string {
                if schema.contains("const") || schema.contains("enum") {
                    let values: Vec<Value> = match schema.find("enum") {
                        Some(values) => values.items().to_vec(),
                        None => schema.find("const").cloned().into_iter().collect(),
                    };
                    let mut choices = Vec::new();
                    for item in &values {
                        // A value ending in a delimiter prefix would admit a
                        // duplicated closer.
                        if format!("{}{close}", item.str()).find(close) != Some(item.str().len()) {
                            return Ok(None);
                        }
                        if self.value_for(schema, item, 0)?.is_some() {
                            choices.push(self.literal(item.str().as_bytes())?);
                        }
                    }
                    self.alt(choices)?
                } else {
                    // A regex may require the raw delimiter itself: its
                    // intersection with native framing could then be empty
                    // for a satisfiable schema; the loose route takes it.
                    if schema.contains("pattern") {
                        return Ok(None);
                    }
                    let matcher = self.raw_string_lexeme(&self.string_predicate(schema), close)?;
                    let nullable = matcher.check(b"").complete;
                    let value = self.lexeme(matcher);
                    if nullable { self.optional(value)? } else { value }
                }
            } else if best_effort {
                // An unsupported keyword elsewhere must not erase this
                // parameter's supported nested constraints.
                if self.probe(original)? {
                    self.visit(original, 1)?
                } else {
                    match ty {
                        "array" => self.generic_array(MAX_DEPTH)?,
                        "object" => self.generic_object(MAX_DEPTH)?,
                        other => self.primitive(other, false)?,
                    }
                }
            } else {
                self.visit(original, 1)?
            };
            let tag = format!(
                "{}{name}{}",
                tags.parameter_open,
                if string { &tags.raw_value_open } else { &tags.typed_value_open }
            );
            let tag = self.literal(tag.as_bytes())?;
            let end = self.literal(end_tag.as_bytes())?;
            members.push((name.clone(), self.seq(vec![tag, value, end])?));
        }
        let body = self.arguments(&members, &required, &BTreeSet::new())?;
        self.grammar.root = if open {
            let wildcard = self.open_tool_parameter(tags, properties)?;
            let wildcards = self.repeat(wildcard)?;
            self.seq(vec![body, wildcards])?
        } else {
            body
        };
        self.finish().map(Some)
    }

    /// Native parameters for schemas `tool_parameters` cannot enforce exactly
    /// (`LooseToolParameters`), as llama.cpp `common/parsers/qwen3-coder.cpp`
    /// and `deepseek.cpp` build them: only the root object's declared
    /// properties are parameters, a parameter admitting strings is raw text,
    /// and other values follow the supported parts of their schema. The
    /// request keeps the template's native syntax instead of a JSON envelope
    ///.
    pub(in crate::json_constraint) fn loose_tool_parameters(
        mut self,
        tags: &TaggedArguments,
    ) -> Result<JsonConstraint, SchemaError> {
        self.ignore_unknown_keys = true;
        let qwen = tags.untyped();
        let close = tags.value_close.as_str();
        // A key ends at the first byte of the value openers.
        let key_end = [char::from(tags.raw_value_open.as_bytes()[0]), '\r', '\n'];
        // A root reference is followed as `tool_parameters` does; other
        // roots that are not objects declare no parameters, as in llama.cpp.
        let mut root = self.schema;
        let mut seen: HashSet<usize> = HashSet::new();
        while let Some(reference) = root.find("$ref") {
            if !seen.insert(address(root)) {
                break;
            }
            match self.reference(reference) {
                Ok(target) => root = target,
                Err(_) => break,
            }
        }
        let mut properties = root.find("properties").filter(|properties| {
            properties.is_object()
                && !["oneOf", "const", "enum"].iter().any(|key| root.contains(key))
        });
        let mut required_alternatives = BTreeSet::new();
        if let Some(any) = root.find("anyOf") {
            if let Some(properties) = properties {
                required_alternatives = Self::required_alternatives(any, properties, &key_end);
            }
            if required_alternatives.is_empty() {
                properties = None;
            }
        }
        let mut required = BTreeSet::new();
        if let (Some(properties), Some(Value::Array(fields))) = (properties, root.find("required"))
        {
            for field in fields {
                if field.is_string() && properties.contains(field.str()) {
                    required.insert(field.str().to_owned());
                }
            }
        }
        let mut members: Vec<(String, u32)> = Vec::new();
        for (name, original) in properties.unwrap_or(&EMPTY_OBJECT).members() {
            // A name holding the tag's own delimiter cannot be read back.
            // Other names, surrounding spaces included, are written literally
            // as llama.cpp does; the parser matches declared names exactly.
            if name.is_empty() || name.contains(key_end) {
                required.remove(name);
                continue;
            }
            let mut types = self.value_types(original);
            if types == 0 {
                types = ALL_VALUE_TYPES;
            }
            let text = types & STRING_TYPE != 0;
            let mut typed = 0;
            if !text || !qwen {
                // Probed separately, productivity included: an unsatisfiable
                // value is guidance here and must not make the tool
                // uncallable.
                typed = if self.probe_finished(original)? {
                    self.visit(original, 1)?
                } else {
                    self.generic_value(MAX_DEPTH)?
                };
            }
            let any_text = self.lexeme(JsonSchemaLexeme::raw_string(&Value::object(), close)?);
            let mut raw = self.optional(any_text)?;
            // A plain string keeps the finite values, lengths and formats
            // `tool_parameters` enforces, so another parameter needing this
            // route never relaxes it. Patterns stay raw, as on both routes.
            if types.count_ones() == 1 && text {
                match self.plain_text(original, close) {
                    Ok(Some(value)) => raw = value,
                    Ok(None) | Err(SchemaError::Empty(_) | SchemaError::Invalid(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            let value = self.tagged_value(tags, name, text, raw, typed, types)?;
            let end = self.literal(format!("{close}{}", tags.parameter_separator).as_bytes())?;
            members.push((name.clone(), self.seq(vec![value, end])?));
        }
        self.grammar.root = self.arguments(&members, &required, &required_alternatives)?;
        self.finish()
    }

    /// The fields a root `anyOf` requires in each branch
    /// (`RequiredAlternatives`). Tagged parsers take the field types from the
    /// root properties, so branches may only change which of those fields
    /// must occur; any other branch gives none.
    fn required_alternatives(
        any: &Value,
        properties: &Value,
        key_end: &[char],
    ) -> BTreeSet<BTreeSet<String>> {
        let Value::Array(branches) = any else {
            return BTreeSet::new();
        };
        let mut alternatives = BTreeSet::new();
        for branch in branches {
            if !branch.is_object()
                || branch.members().iter().any(|(key, _)| key != "required" && !annotation(key))
            {
                return BTreeSet::new();
            }
            let mut names = BTreeSet::new();
            if let Some(fields) = branch.find("required") {
                let Value::Array(fields) = fields else {
                    return BTreeSet::new();
                };
                for name in fields {
                    if !name.is_string()
                        || !properties.contains(name.str())
                        || name.str().is_empty()
                        || name.str().contains(key_end)
                    {
                        return BTreeSet::new();
                    }
                    names.insert(name.str().to_owned());
                }
            }
            alternatives.insert(names);
        }
        alternatives
    }

    /// The raw value of a plain string parameter with its finite values,
    /// lengths and formats, or `None` for any other schema.
    pub(super) fn plain_text(
        &mut self,
        original: &'a Value,
        close: &str,
    ) -> Result<Option<u32>, SchemaError> {
        let Some(native) = self.native_schema(original)? else {
            return Ok(None);
        };
        // A typeless const/enum takes the types of its values, as in `visit`.
        let value_typed = self.value_typed(native)?;
        let schema = value_typed.as_deref().unwrap_or(native);
        if schema.member_str("type", "") != "string"
            || !schema.find("type").is_some_and(Value::is_string)
            || schema.contains("anyOf")
            || schema.contains("pattern")
        {
            return Ok(None);
        }
        if schema.contains("const") || schema.contains("enum") {
            let values: Vec<Value> = match schema.find("enum") {
                Some(values) => values.items().to_vec(),
                None => schema.find("const").cloned().into_iter().collect(),
            };
            let mut choices = Vec::new();
            let mut literal = true;
            for item in &values {
                literal = literal
                    && item.is_string()
                    && format!("{}{close}", item.str()).find(close) == Some(item.str().len());
                if literal && self.value_for(schema, item, 0)?.is_some() {
                    choices.push(self.literal(item.str().as_bytes())?);
                }
            }
            return if literal && !choices.is_empty() {
                self.alt(choices).map(Some)
            } else {
                Ok(None)
            };
        }
        let matcher = self.raw_string_lexeme(&self.string_predicate(schema), close)?;
        let nullable = matcher.check(b"").complete;
        let value = self.lexeme(matcher);
        if nullable { self.optional(value).map(Some) } else { Ok(Some(value)) }
    }

    /// Native arguments in any order (`Arguments`): small objects share
    /// subset suffixes; wide ones are a request-local subset instead of all
    /// 2^N subsets or a forced declaration order.
    /// Required fields and one use per parameter name hold in both forms;
    /// `required_alternatives`, when given, adds the fields one of its sets
    /// requires.
    pub(super) fn arguments(
        &mut self,
        members: &[(String, u32)],
        required: &BTreeSet<String>,
        required_alternatives: &BTreeSet<BTreeSet<String>>,
    ) -> Result<u32, SchemaError> {
        if members.len() > 10 {
            if !required_alternatives.is_empty() {
                let mut remaining = BTreeSet::new();
                for names in required_alternatives {
                    let names: BTreeSet<String> = names.difference(required).cloned().collect();
                    if names.is_empty() {
                        return self.arguments(members, required, &BTreeSet::new());
                    }
                    remaining.insert(names);
                }
                // Wide lists have a request-local state per alternative.
                // Bound the initial expansion to the same budget as the
                // ordinary matcher.
                if remaining.len() > MAX_STATES / members.len() {
                    return Err(invalid("native argument alternatives exceed the state limit"));
                }
                let mut alternatives = Vec::with_capacity(remaining.len());
                for mut names in remaining {
                    names.extend(required.iter().cloned());
                    alternatives.push(self.arguments(members, &names, &BTreeSet::new())?);
                }
                return self.alt(alternatives);
            }
            let mut set = ArgumentSet {
                members: Vec::with_capacity(members.len()),
                required: vec![0; members.len().div_ceil(64)],
            };
            for (i, (name, rule)) in members.iter().enumerate() {
                set.members.push(*rule);
                if required.contains(name) {
                    set.required[i / 64] |= 1 << (i % 64);
                }
            }
            let id = self.grammar.argument_sets.len() as u32;
            self.grammar.argument_sets.push(set);
            return self.seq(vec![ARGUMENTS | id]);
        }
        let mask = |names: &BTreeSet<String>| {
            members
                .iter()
                .enumerate()
                .filter(|(_, (name, _))| names.contains(name))
                .fold(0_u32, |mask, (i, _)| mask | (1 << i))
        };
        let common = mask(required);
        let mut requirements: BTreeSet<u32> =
            required_alternatives.iter().map(|names| common | mask(names)).collect();
        if requirements.is_empty() {
            requirements.insert(common);
        }
        let mut suffixes = BTreeMap::new();
        self.native_suffix(members, &requirements, 0, &mut suffixes)
    }

    /// The members not yet in `used`, in any order, each at most once; the
    /// list may end once `used` covers one of the `requirements` masks.
    pub(super) fn native_suffix(
        &mut self,
        members: &[(String, u32)],
        requirements: &BTreeSet<u32>,
        used: u32,
        suffixes: &mut BTreeMap<u32, u32>,
    ) -> Result<u32, SchemaError> {
        if let Some(&id) = suffixes.get(&used) {
            return Ok(id);
        }
        let mut alternatives: Rule = Vec::new();
        for (i, (_, rule)) in members.iter().enumerate() {
            if used & (1 << i) != 0 {
                continue;
            }
            let rest = self.native_suffix(members, requirements, used | (1 << i), suffixes)?;
            alternatives.push(vec![*rule, rest]);
        }
        if requirements.iter().any(|&needed| used & needed == needed) {
            alternatives.push(Vec::new());
        }
        let id = self.new_rule(alternatives)?;
        suffixes.insert(used, id);
        Ok(id)
    }

    /// Best-effort native framing of a non-strict tool without declared
    /// argument types (`OpenToolParameters`): the model's own string or DSML
    /// typed values.
    pub(in crate::json_constraint) fn open_tool_parameters(
        mut self,
        tags: &TaggedArguments,
    ) -> Result<JsonConstraint, SchemaError> {
        let parameter = self.open_tool_parameter(tags, &EMPTY_OBJECT)?;
        self.grammar.root = self.repeat(parameter)?;
        self.finish()
    }

    /// One parameter of any name outside `properties` (`OpenToolParameter`).
    pub(super) fn open_tool_parameter(
        &mut self,
        tags: &TaggedArguments,
        properties: &Value,
    ) -> Result<u32, SchemaError> {
        // Dynamic names must survive the native parser's trimming and contain
        // no tag or attribute delimiter; values keep literal UTF-8.
        const NAME: &str = r#"^[^<>"=\s](?:[^<>"=\r\n]*[^<>"=\s])?$"#;
        let pattern = if properties.is_empty() {
            NAME.to_owned()
        } else {
            exclude_names(properties, &NAME[1..])
        };
        let name_schema = Value::object().with("type", "string").with("pattern", pattern);
        let key_end = &tags.raw_value_open[..1];
        let name = self.lexeme(JsonSchemaLexeme::raw_string(&name_schema, key_end)?);
        let close = tags.value_close.as_str();
        let raw = self.lexeme(JsonSchemaLexeme::raw_string(&Value::object(), close)?);
        let raw = self.optional(raw)?;
        let value = if tags.untyped() {
            let tag = self.literal(tags.raw_value_open.as_bytes())?;
            self.seq(vec![tag, raw])?
        } else {
            let string = self.literal(tags.raw_value_open.as_bytes())?;
            let string = self.seq(vec![string, raw])?;
            let other = self.literal(tags.typed_value_open.as_bytes())?;
            let any = self.generic_value(MAX_DEPTH)?;
            let other = self.seq(vec![other, any])?;
            self.alt(vec![string, other])?
        };
        let open = self.literal(tags.parameter_open.as_bytes())?;
        let end = self.literal(format!("{close}{}", tags.parameter_separator).as_bytes())?;
        self.seq(vec![open, name, value, end])
    }

    /// A tagged parameter's opening tag and value: untyped tags (Qwen's)
    /// take raw text when the parameter admits strings, typed tags offer the
    /// raw and the JSON form where the schema allows each.
    fn tagged_value(
        &mut self,
        tags: &TaggedArguments,
        name: &str,
        text: bool,
        raw: u32,
        typed: u32,
        types: ValueTypes,
    ) -> Result<u32, SchemaError> {
        if tags.untyped() {
            let tag = self.literal(
                format!("{}{name}{}", tags.parameter_open, tags.raw_value_open).as_bytes(),
            )?;
            return self.seq(vec![tag, if text { raw } else { typed }]);
        }
        let mut choices = Vec::new();
        if text {
            let string = self.literal(
                format!("{}{name}{}", tags.parameter_open, tags.raw_value_open).as_bytes(),
            )?;
            choices.push(self.seq(vec![string, raw])?);
        }
        if types.count_ones() > u32::from(text) {
            let other = self.literal(
                format!("{}{name}{}", tags.parameter_open, tags.typed_value_open).as_bytes(),
            )?;
            choices.push(self.seq(vec![other, typed])?);
        }
        self.alt(choices)
    }

    /// Whether `schema` compiles on its own into a productive grammar, with
    /// unknown keys ignored (the loose route's probe).
    pub(super) fn probe_finished(&self, schema: &Value) -> Result<bool, SchemaError> {
        let mut probe =
            Compiler::new(self.schema, self.strict, true)?.with_regex_cache(&self.regex_cache);
        probe.ignore_unknown_keys = true;
        match probe.visit(schema, 1).and_then(|root| {
            probe.grammar.root = root;
            probe.finish()
        }) {
            Ok(_) => Ok(true),
            Err(SchemaError::Empty(_) | SchemaError::Invalid(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Whether `schema` compiles on its own; a separate compiler, since a
    /// failed visit can leave unfinished recursive rules behind.
    pub(super) fn probe(&self, schema: &Value) -> Result<bool, SchemaError> {
        let mut probe =
            Compiler::new(self.schema, self.strict, true)?.with_regex_cache(&self.regex_cache);
        probe.ignore_unknown_keys = self.ignore_unknown_keys;
        match probe.visit(schema, 1) {
            Ok(_) => Ok(true),
            Err(SchemaError::Empty(_) | SchemaError::Invalid(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }
}
