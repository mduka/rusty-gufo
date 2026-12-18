//! Port of `tests/core/json_constraint_test.cpp`.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Barrier, Mutex, MutexGuard, PoisonError};

use gufo_core::json::{Value, parse_str};
use gufo_core::json_constraint::{
    ConstraintVocabulary, JsonConstraint, Piece, SchemaError, State, TokenConstraint, ToolFormat,
    WhitespaceStyle,
};
use gufo_core::sampling::{SamplerState, SamplingConfig, TokenId};

/// The grammar caches are process-wide and bounded; identity checks must
/// not race another test's compilations.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn parse(text: &str) -> Value {
    parse_str(text).unwrap()
}

fn compile(schema: &str, strict: bool) -> Arc<JsonConstraint> {
    JsonConstraint::compile(&parse(schema), strict).unwrap()
}

fn accepts(grammar: &JsonConstraint, text: impl AsRef<[u8]>) -> bool {
    let mut state = grammar.start().unwrap();
    for &byte in text.as_ref() {
        state = grammar.advance(&state, byte).unwrap();
        if state.is_empty() {
            return false;
        }
    }
    grammar.complete(&state)
}

fn prefix_allowed(grammar: &JsonConstraint, text: impl AsRef<[u8]>) -> bool {
    let mut state = grammar.start().unwrap();
    for &byte in text.as_ref() {
        state = grammar.advance(&state, byte).unwrap();
    }
    !state.is_empty()
}

fn vocabulary(pieces: &[&[u8]], stop: usize) -> Arc<ConstraintVocabulary> {
    Arc::new(
        ConstraintVocabulary::new(pieces.len() as u32, |i| {
            Ok(Piece { text: pieces[i as usize].to_vec(), stop: i as usize == stop })
        })
        .unwrap(),
    )
}

/// A schema with the single required property `x`.
fn property(schema: &str) -> Arc<JsonConstraint> {
    compile(
        &format!(
            r#"{{"type":"object","properties":{{"x":{schema}}},"required":["x"],"additionalProperties":false}}"#
        ),
        true,
    )
}

fn x(value: &str) -> String {
    format!(r#"{{"x":{value}}}"#)
}

#[test]
fn json_language() {
    let _serial = serial();
    let grammar = JsonConstraint::object().unwrap();
    for valid in [
        "{}",
        r#"{"a":[null,true,false,0,-2,1.25,2e-3]}"#,
        r#"{"x":"\"\\\/\b\f\n\r\té😀"}"#,
        "{\"utf8\":\"é 中 😀\"}",
        " \n { \"nested\" : {\"a\":1} } \t",
    ] {
        assert!(accepts(&grammar, valid), "{valid}");
    }
    for invalid in [
        &b"[]"[..],
        b"null",
        b"{",
        b"{}{}",
        br#"{"a":01}"#,
        br#"{"a":1.}"#,
        br#"{"a":+1}"#,
        br#"{"a":NaN}"#,
        br#"{"a":[1,]}"#,
        br#"{"a":"\uDE00"}"#,
        br#"{"a":"\uD83Dx"}"#,
        br#"{"a":"\uD83D\u0000"}"#,
        b"{\"x\":\"\n\"}",
        b"{\"x\":\"\xc0\x80\"}",
        b"{\"x\":\"\xed\xa0\x80\"}",
    ] {
        assert!(!accepts(&grammar, invalid), "{}", String::from_utf8_lossy(invalid));
    }
    assert!(accepts(&grammar, "\n".repeat(32) + "{}"));
    assert!(!accepts(&grammar, "\n".repeat(33) + "{}"));
    assert!(accepts(&grammar, format!("{{\"text\":\"{}\"}}", " ".repeat(100))));
}

#[test]
fn schema_language() {
    let _serial = serial();
    let schema = parse(
        r#"{
    "type":"object","properties":{
      "name":{"type":"string","enum":["red","blue"]},
      "values":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2},
      "optional":{"anyOf":[{"type":"boolean"},{"type":"null"}]}
    },"required":["name","values","optional"],"additionalProperties":false
  }"#,
    );
    let grammar = JsonConstraint::compile(&schema, true).unwrap();
    assert!(Arc::ptr_eq(&grammar, &JsonConstraint::compile(&schema, true).unwrap()));
    for valid in [
        r#"{"name":"red","values":[1],"optional":null}"#,
        r#"{"name":"blue","values":[-1,2],"optional":true}"#,
    ] {
        assert!(accepts(&grammar, valid), "{valid}");
    }
    for invalid in [
        r#"{"name":"green","values":[1],"optional":null}"#,
        r#"{"name":"red","values":[],"optional":null}"#,
        r#"{"name":"red","values":[1,2,3],"optional":null}"#,
        r#"{"name":"red","values":[1.2],"optional":null}"#,
        r#"{"name":"red","values":[1]}"#,
        r#"{"name":"red","values":[1],"optional":null,"extra":1}"#,
    ] {
        assert!(!accepts(&grammar, invalid), "{invalid}");
    }
    let optional = compile(
        r#"{
    "type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},
    "additionalProperties":false}"#,
        false,
    );
    for text in ["{}", "{\"a\":1}", "{\"b\":true}", "{\"a\":1,\"b\":true}"] {
        assert!(accepts(&optional, text), "{text}");
    }
    assert!(!accepts(&optional, "{\"b\":true,}"));
    let unbounded = compile(
        r#"{
    "type":"object","properties":{"x":{"type":"array","items":{"type":"null"},"minItems":2}},
    "required":["x"],"additionalProperties":false}"#,
        true,
    );
    assert!(!accepts(&unbounded, "{\"x\":[null]}"));
    let many = format!("{{\"x\":[null{}]}}", ",null".repeat(299));
    assert!(accepts(&unbounded, many));
    let referenced = compile(
        r##"{
    "type":"object","properties":{"x":{"$ref":"#/$defs/Label"}},
    "required":["x"],"additionalProperties":false,
    "$defs":{"Label":{"type":["string","null"],"enum":["a",null]}}
  }"##,
        true,
    );
    assert!(accepts(&referenced, "{\"x\":null}"));
    assert!(accepts(&referenced, "{\"x\":\"a\"}"));
    assert!(!accepts(&referenced, "{\"x\":\"b\"}"));
}

/// Grist's strict `query_document` schema (Gufo #1051), also used inside
/// native tags.
#[test]
fn type_unions() {
    let _serial = serial();
    let schema = parse(
        r#"{"type":"object","properties":{
            "query":{"type":"string"},
            "args":{"type":["array","null"],"items":{
              "type":["string","number","boolean","null"]}}},
          "required":["query","args"],"additionalProperties":false}"#,
    );
    let response = JsonConstraint::compile(&schema, true).unwrap();
    assert!(accepts(&response, r#"{"query":"SELECT ?","args":["a",1,2.5,true,false,null]}"#));
    for strict in [false, true] {
        for format in [ToolFormat::Json, ToolFormat::Qwen, ToolFormat::DeepSeek] {
            let grammar =
                JsonConstraint::tool_parameters(&schema, strict, format).unwrap().unwrap();
            let arguments = |value: &str| match format {
                ToolFormat::Json => format!(r#"{{"query":"SELECT ?","args":{value}}}"#),
                ToolFormat::Qwen => format!(
                    "<parameter=query>\nSELECT ?\n</parameter>\n<parameter=args>\n{value}\n</parameter>\n"
                ),
                _ => format!(
                    "<｜DSML｜parameter name=\"query\" string=\"true\">SELECT ?</｜DSML｜parameter>\n\
                     <｜DSML｜parameter name=\"args\" string=\"false\">{value}</｜DSML｜parameter>\n"
                ),
            };
            for valid in [r#"["a",1,2.5,true,false,null]"#, "[]", "null"] {
                assert!(accepts(&grammar, arguments(valid)), "{format:?} {valid}");
            }
            for invalid in ["[{}]", "[[]]", "1", r#""text""#, "[1,]"] {
                assert!(!accepts(&grammar, arguments(invalid)), "{format:?} {invalid}");
            }
            assert!(!accepts(&grammar, "{}"));
        }
    }
    // Constraints apply to their own type; adding alternatives must not drop
    // them.
    let bounded = property(
        r#"{"type":["string","integer","boolean","null"],
            "minLength":2,"maxLength":3,"minimum":2,"maximum":4}"#,
    );
    for valid in [r#""ab""#, "2", "4", "true", "null"] {
        assert!(accepts(&bounded, x(valid)), "{valid}");
    }
    for invalid in [r#""a""#, r#""abcd""#, "1", "5", "2.5", "[]", "{}"] {
        assert!(!accepts(&bounded, x(invalid)), "{invalid}");
    }
    let finite =
        property(r#"{"type":["string","number","boolean","null"],"enum":["a",2,true,null]}"#);
    for valid in [r#""a""#, "2", "true", "null"] {
        assert!(accepts(&finite, x(valid)), "{valid}");
    }
    for invalid in [r#""b""#, "3", "false"] {
        assert!(!accepts(&finite, x(invalid)), "{invalid}");
    }
    // An impossible branch leaves the others.
    let partly_empty = property(r#"{"type":["string","integer"],"minimum":5,"maximum":2}"#);
    assert!(accepts(&partly_empty, x(r#""a""#)));
    assert!(!accepts(&partly_empty, x("3")));
    // Overlapping types intersect once.
    let overlap = property(
        r#"{"type":["number","integer","string"],
            "anyOf":[{"type":["integer","number"]},{"type":"string"}]}"#,
    );
    for valid in ["0", "-1", "1.5", r#""a""#] {
        assert!(accepts(&overlap, x(valid)), "{valid}");
    }
    assert!(!accepts(&overlap, x("true")));
    for invalid in [
        r#"{"type":[]}"#,
        r#"{"type":["string",1]}"#,
        r#"{"type":["string","bogus"]}"#,
        r#"{"type":["string","string"]}"#,
    ] {
        let error = JsonConstraint::compile(
            &parse(&format!(
                r#"{{"type":"object","properties":{{"x":{invalid}}},"required":["x"],"additionalProperties":false}}"#
            )),
            true,
        )
        .unwrap_err();
        assert!(matches!(error, SchemaError::Invalid(_)), "{invalid}: {error:?}");
    }
}

#[test]
fn rejected_schemas() {
    let _serial = serial();
    for input in [
        r#"{"type":"array","items":{"type":"integer"}}"#,
        r#"{"type":"object","properties":{},"additionalProperties":true}"#,
        r#"{"type":"object","properties":{},"additionalProperties":false,"oneOf":[]}"#,
        r#"{"type":"object","properties":{"x":{"type":"string","pattern":"["}},"additionalProperties":false,"required":["x"]}"#,
        r#"{"type":"object","properties":{"x":{"type":"integer"}},"additionalProperties":false}"#,
        r#"{"type":"object","properties":{"x":{"type":"string","anyOf":[true,{"type":"string"}]}},"required":["x"],"additionalProperties":false}"#,
        r#"{"type":"object","properties":{"x":{"type":"string","anyOf":[{"anyOf":"invalid"},{"type":"string"}]}},"required":["x"],"additionalProperties":false}"#,
        r#"{"type":"object","properties":{"x":{"type":"array","items":{"type":"null"},"minItems":2,"maxItems":1}},"required":["x"],"additionalProperties":false}"#,
        r#"{"type":"object","properties":{"x":{"$ref":"https://example.invalid/schema"}},"required":["x"],"additionalProperties":false}"#,
        r##"{"type":"object","properties":{},"additionalProperties":false,"$defs":{"x":{"$ref":"#/$defs/x"}}}"##,
        r#"{"type":"object","properties":{},"additionalProperties":false,"$defs":{"x":{"type":"string","bad":1}}}"#,
    ] {
        let error = JsonConstraint::compile(&parse(input), true).unwrap_err();
        assert!(
            matches!(error, SchemaError::Empty(_) | SchemaError::Invalid(_)),
            "{input}: {error:?}"
        );
    }
    // The server keys its HTTP errors on the message.
    let empty = JsonConstraint::compile(
        &parse(
            r#"{"type":"object","properties":{"x":{"type":"array","items":{"type":"null"},"minItems":2,"maxItems":1}},"required":["x"],"additionalProperties":false}"#,
        ),
        true,
    )
    .unwrap_err();
    assert_eq!(empty, SchemaError::Empty("JSON Schema: schema has no finite value".into()));
    let unsupported = JsonConstraint::compile(
        &parse(r#"{"type":"object","properties":{},"additionalProperties":false,"oneOf":[]}"#),
        true,
    )
    .unwrap_err();
    assert_eq!(unsupported, SchemaError::Invalid("JSON Schema: unsupported keyword: oneOf".into()));
}

/// The 2 MiB limit holds for the serialized schema itself, whatever the
/// cache key adds (`TestSchemaSizeLimit`).
#[test]
fn schema_size_limit() {
    let _serial = serial();
    const LIMIT: usize = 2 * 1024 * 1024;
    let mut schema = parse(r#"{"type":"object","additionalProperties":false,"description":""}"#);
    let overhead = schema.dump().unwrap().len();
    schema.set("description", "a".repeat(LIMIT - overhead));
    assert_eq!(schema.dump().unwrap().len(), LIMIT);
    assert!(accepts(&JsonConstraint::compile_response(&schema, true).unwrap(), "{}"));
    schema.set("description", "a".repeat(LIMIT + 1 - overhead));
    let error = JsonConstraint::compile_response(&schema, true).unwrap_err();
    assert!(
        matches!(&error, SchemaError::Invalid(message) if message.contains("maximum schema size")),
        "{error:?}"
    );
}

/// A root `anyOf` of objects, one per tool as agent frameworks send it, up to
/// 32 branches with each branch's arguments enforced; other roots stay
/// refused (`TestRootAnyOfObjects`).
#[test]
fn root_any_of_objects() {
    let _serial = serial();
    // As response_format compiles them: open objects unless strict.
    let compile_format = |schema: &str, strict: bool| {
        let schema = parse(schema);
        if strict {
            JsonConstraint::compile(&schema, true)
        } else {
            JsonConstraint::compile_response(&schema, false)
        }
    };
    for strict in [true, false] {
        let branches: Vec<String> = (0..32)
            .map(|i| {
                format!(
                    r#"{{"type":"object","properties":{{"tool":{{"const":"t{i}"}},"arg":{{"type":"string"}}}},"required":["tool","arg"]{}}}"#,
                    if strict { r#","additionalProperties":false"# } else { "" }
                )
            })
            .collect();
        let grammar =
            compile_format(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(",")), strict).unwrap();
        assert!(accepts(&grammar, r#"{"tool":"t3","arg":"hello"}"#));
        assert!(accepts(&grammar, r#" {"tool": "t31", "arg": ""} "#));
        assert!(!accepts(&grammar, r#"{"tool":"t3"}"#));
        assert!(!accepts(&grammar, r#"{"tool":"t32","arg":"x"}"#));
        assert!(!accepts(&grammar, r#"{"tool":"t3","arg":1}"#));
        assert!(!accepts(&grammar, r#"["t3"]"#));
    }
    // A const or enum without a type takes the types of its values.
    let mixed = compile(
        r#"{"type":"object","properties":{"x":{"enum":["a",1,null]}},
            "required":["x"],"additionalProperties":false}"#,
        true,
    );
    for text in [r#"{"x":"a"}"#, r#"{"x":1}"#, r#"{"x":null}"#] {
        assert!(accepts(&mixed, text), "{text}");
    }
    for text in [r#"{"x":"b"}"#, r#"{"x":2}"#, r#"{"x":true}"#] {
        assert!(!accepts(&mixed, text), "{text}");
    }
    // Typeless branches inherit the root's object type; references resolve.
    let inherited = compile(
        r##"{
    "type":"object","anyOf":[
      {"properties":{"a":{"type":"integer"}},"required":["a"],
       "additionalProperties":false},
      {"$ref":"#/$defs/B"}],
    "$defs":{"B":{"type":"object","properties":{"b":{"type":"string"}},
                  "required":["b"],"additionalProperties":false}}}"##,
        true,
    );
    assert!(accepts(&inherited, r#"{"a":1}"#));
    assert!(accepts(&inherited, r#"{"b":"x"}"#));
    assert!(!accepts(&inherited, r#"{"a":"x"}"#));
    assert!(!accepts(&inherited, r#"{"c":1}"#));
    for input in [
        r#"{"anyOf":[{"type":"object","properties":{}},{"type":"string"}]}"#,
        r#"{"anyOf":[{"type":"object","properties":{}},{"properties":{}}]}"#,
        r#"{"anyOf":[]}"#,
        r#"{"anyOf":{"type":"object"}}"#,
        r#"{"type":"string","anyOf":[{"type":"object"}]}"#,
        r##"{"anyOf":[{"$ref":"#/$defs/S"}],"$defs":{"S":{"type":"string"}}}"##,
        // A oneOf whose branches share a tag value is not exclusive.
        r#"{"oneOf":[
         {"type":"object","properties":{"k":{"const":"a"}},"required":["k"],
          "additionalProperties":false},
         {"type":"object","properties":{"k":{"enum":["a","b"]}},
          "required":["k"],"additionalProperties":false}]}"#,
        // Nor is one whose tag is optional.
        r#"{"oneOf":[
         {"type":"object","properties":{"k":{"const":"a"}},
          "additionalProperties":false},
         {"type":"object","properties":{"k":{"const":"b"}},
          "additionalProperties":false}]}"#,
    ] {
        assert!(JsonConstraint::compile(&parse(input), true).is_err(), "{input}");
    }
    // References make a schema a DAG: a short $defs chain of 15 levels, each
    // an anyOf of four references to the next, must not walk its 4^15 paths.
    // The last root branch is a string, so the root is refused.
    let mut defs = Vec::new();
    for level in 0..15 {
        let branches: Vec<String> = (0..4)
            .map(|branch| {
                if level == 0 && branch == 3 {
                    r#"{"type":"string"}"#.to_owned()
                } else {
                    format!(r##"{{"$ref":"#/$defs/L{}"}}"##, level + 1)
                }
            })
            .collect();
        defs.push(format!(r#""L{level}":{{"anyOf":[{}]}}"#, branches.join(",")));
    }
    defs.push(r#""L15":{"type":"object"}"#.to_owned());
    let chain = format!(r##"{{"$defs":{{{}}},"$ref":"#/$defs/L0"}}"##, defs.join(","));
    let Err(error) = compile_format(&chain, false) else {
        panic!("a string branch is not an object");
    };
    assert!(error.to_string().contains("anyOf of objects"), "{error}");
    // A root "type": ["object"] is an object.
    let listed = compile_format(
        r#"{"type":["object"],"properties":{"a":{"type":"integer"}},"required":["a"]}"#,
        false,
    )
    .unwrap();
    assert!(accepts(&listed, r#"{"a":1}"#));
    assert!(!accepts(&listed, "1"));
    // A discriminated oneOf, as Pydantic writes it, is its anyOf; strict too.
    let pydantic = compile(
        r##"{
    "oneOf":[{"$ref":"#/$defs/Cat"},{"$ref":"#/$defs/Dog"}],
    "discriminator":{"propertyName":"pet",
                     "mapping":{"cat":"#/$defs/Cat","dog":"#/$defs/Dog"}},
    "$defs":{
      "Cat":{"type":"object","title":"Cat","properties":{
        "pet":{"const":"cat","title":"Pet"},"lives":{"type":"integer"}},
        "required":["pet","lives"],"additionalProperties":false},
      "Dog":{"type":"object","title":"Dog","properties":{
        "pet":{"const":"dog","title":"Pet"},"bark":{"type":"string"}},
        "required":["pet","bark"],"additionalProperties":false}}}"##,
        true,
    );
    assert!(accepts(&pydantic, r#"{"pet":"cat","lives":9}"#));
    assert!(accepts(&pydantic, r#"{"pet":"dog","bark":"woof"}"#));
    assert!(!accepts(&pydantic, r#"{"pet":"cat","bark":"woof"}"#));
    assert!(!accepts(&pydantic, r#"{"pet":"cow","lives":1}"#));
    // A typeless const ignores the keywords of other types, as JSON Schema
    // does: minLength does not apply to the number 5.
    let number = compile(
        r#"{"type":"object","properties":{"x":{"const":5,"minLength":2}},
            "required":["x"],"additionalProperties":false}"#,
        true,
    );
    assert!(accepts(&number, r#"{"x":5}"#));
    assert!(!accepts(&number, r#"{"x":6}"#));
    // The root's shared properties come before each branch's, as declared.
    let shared = compile_format(
        r#"{"type":"object","properties":{"id":{"type":"integer"}},
            "required":["id"],"anyOf":[
              {"properties":{"a":{"type":"string"}},"required":["a"]},
              {"properties":{"b":{"type":"string"}},"required":["b"]}]}"#,
        false,
    )
    .unwrap();
    assert!(accepts(&shared, r#"{"id":1,"a":"x"}"#));
    assert!(accepts(&shared, r#"{"id":1,"b":"x"}"#));
    assert!(!accepts(&shared, r#"{"id":1}"#));
    // Native tags enforce a typeless string enum as they do a typed one.
    let modes = parse(
        r#"{"type":"object","properties":{
    "mode":{"enum":["eco","boost"]}},"required":["mode"],
    "additionalProperties":false}"#,
    );
    for format in [ToolFormat::Qwen, ToolFormat::DeepSeek] {
        for strict in [true, false] {
            let call = |mode: &str| match format {
                ToolFormat::Qwen => format!(
                    "<tool_call>\n<function=f>\n<parameter=mode>\n{mode}\n</parameter>\n</function>\n</tool_call>"
                ),
                _ => format!(
                    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\
                     <｜DSML｜parameter name=\"mode\" string=\"true\">{mode}</｜DSML｜parameter>\n\
                     </｜DSML｜invoke>\n</｜DSML｜tool_calls>"
                ),
            };
            let parameters =
                JsonConstraint::tool_parameters(&modes, strict, format).unwrap().unwrap();
            let tools = JsonConstraint::with_tools(
                None,
                vec![("f".into(), parameters)],
                true,
                false,
                format,
            )
            .unwrap()
            .unwrap();
            assert!(accepts(&tools, call("boost")), "{format:?} strict={strict}");
            assert!(!accepts(&tools, call("turbo")), "{format:?} strict={strict}");
        }
    }
}

/// Annotations describe a schema without constraining values, so even strict
/// schemas accept them and compile to the same language as without them
/// (the Vercel AI SDK always sends `$schema`).
#[test]
fn schema_annotations() {
    let _serial = serial();
    let annotated = parse(
        r##"{
        "$schema":"https://json-schema.org/draft/2020-12/schema",
        "$comment":"generated","type":"object","title":"Out",
        "properties":{
          "greeting":{"type":"string","default":"hi","examples":["hello"]},
          "sentiment":{"$ref":"#/$defs/S","deprecated":false,"readOnly":true},
          "score":{"anyOf":[{"type":"integer"},{"type":"null"}],"writeOnly":false,
                   "$comment":"nullable"}},
        "required":["greeting","sentiment","score"],"additionalProperties":false,
        "$defs":{"S":{"type":"string","enum":["positive","negative","neutral"],
                      "description":"label"}}}"##,
    );
    let plain = parse(
        r##"{
        "type":"object",
        "properties":{
          "greeting":{"type":"string"},
          "sentiment":{"$ref":"#/$defs/S"},
          "score":{"anyOf":[{"type":"integer"},{"type":"null"}]}},
        "required":["greeting","sentiment","score"],"additionalProperties":false,
        "$defs":{"S":{"type":"string","enum":["positive","negative","neutral"]}}}"##,
    );
    for open in [false, true] {
        let compile = |schema: &Value| {
            if open {
                JsonConstraint::compile_response(schema, true).unwrap()
            } else {
                JsonConstraint::compile(schema, true).unwrap()
            }
        };
        let (expected, actual) = (compile(&plain), compile(&annotated));
        for text in [
            r#"{"greeting":"hi","sentiment":"neutral","score":null}"#,
            r#"{"greeting":"hi","sentiment":"positive","score":3}"#,
            r#"{"greeting":"hi","sentiment":"happy","score":3}"#,
            r#"{"greeting":"hi","sentiment":"neutral"}"#,
            r#"{"greeting":"hi","sentiment":"neutral","score":"x"}"#,
            r#"{"greeting":"hi","sentiment":"neutral","score":1,"x":0}"#,
        ] {
            assert_eq!(accepts(&actual, text), accepts(&expected, text), "{text}");
        }
        assert!(accepts(&actual, r#"{"greeting":"hi","sentiment":"neutral","score":null}"#));
    }
    for invalid in [
        r#"{"$schema":1,"type":"object","properties":{},"additionalProperties":false}"#,
        r#"{"$comment":[],"type":"object","properties":{},"additionalProperties":false}"#,
    ] {
        let error = JsonConstraint::compile(&parse(invalid), true).unwrap_err();
        assert!(matches!(error, SchemaError::Invalid(_)), "{invalid}: {error:?}");
    }
}

#[test]
fn schema_intersections() {
    let _serial = serial();
    let grammar = compile(
        r##"{
    "type":"object","properties":{
      "tag":{"$ref":"#/$defs/tag","pattern":"b","minLength":2,"maxLength":3},
      "n":{"$ref":"#/$defs/n","maximum":7},
      "record":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},
        "required":["a","b"],"additionalProperties":false,
        "enum":[{"b":true,"a":1},{"a":2,"b":false}]},
      "list":{"type":"array","items":{"type":"integer","minimum":0},
        "enum":[[1,2],[-1],[2]],"minItems":2}
    },"required":["tag","n","record","list"],"additionalProperties":false,
    "$defs":{"tag":{"type":"string","pattern":"^a","maxLength":8},
             "n":{"type":"integer","minimum":2,"maximum":10}}
  }"##,
        true,
    );
    assert!(accepts(&grammar, r#"{"tag":"ab","n":7,"record":{"a":1,"b":true},"list":[1, 2]}"#));
    for text in [
        r#"{"tag":"ac","n":7,"record":{"a":1,"b":true},"list":[1,2]}"#,
        r#"{"tag":"ab","n":8,"record":{"a":1,"b":true},"list":[1,2]}"#,
        r#"{"tag":"ab","n":7,"record":{"a":1,"b":false},"list":[1,2]}"#,
        r#"{"tag":"ab","n":7,"record":{"a":1,"b":true},"list":[2]}"#,
    ] {
        assert!(!accepts(&grammar, text), "{text}");
    }
    let boundaries = compile(
        r#"{
    "type":"object","properties":{"x":{"type":"string","pattern":"\\bcat\\b"},
    "y":{"type":"string","pattern":"^\\u{1f600}\\cJ\\0$"}},
    "required":["x","y"],"additionalProperties":false}"#,
        true,
    );
    assert!(accepts(&boundaries, r#"{"x":"cat!","y":"😀\n\u0000"}"#));
    assert!(!accepts(&boundaries, r#"{"x":"cats","y":"😀\n\u0000"}"#));
    let any = compile(
        r#"{
    "type":"object","properties":{"x":{"anyOf":[
      {"type":"integer","minimum":1},{"type":"integer","minimum":4}],
      "maximum":5}},"required":["x"],"additionalProperties":false}"#,
        true,
    );
    assert!(accepts(&any, "{\"x\":5}"));
    assert!(!accepts(&any, "{\"x\":6}"));
    let partial = compile(
        r#"{
    "type":"object","properties":{"x":{"anyOf":[
      {"type":"integer","minimum":6},{"type":"integer","minimum":1}],
      "maximum":5}},"required":["x"],"additionalProperties":false}"#,
        true,
    );
    assert!(accepts(&partial, "{\"x\":2}"));
    assert!(!accepts(&partial, "{\"x\":6}"));
    let dead = compile(
        r#"{
    "type":"object","properties":{"x":{"anyOf":[
      {"type":"string","pattern":"^a$","minLength":2},
      {"type":"string","const":"b"}]}},
    "required":["x"],"additionalProperties":false}"#,
        true,
    );
    assert!(!prefix_allowed(&dead, "{\"x\":\"a"));
    assert!(accepts(&dead, "{\"x\":\"b\"}"));
    let multiples = compile(
        r##"{
    "type":"object","properties":{"x":{"$ref":"#/$defs/N","multipleOf":0.3}},
    "required":["x"],"additionalProperties":false,
    "$defs":{"N":{"type":"number","multipleOf":0.2}}}"##,
        true,
    );
    assert!(accepts(&multiples, r#"{"x":0.6}"#));
    assert!(accepts(&multiples, r#"{"x":-1.20}"#));
    assert!(!accepts(&multiples, r#"{"x":0.3}"#));
    assert!(!accepts(&multiples, r#"{"x":0.4}"#));
    let formats = compile(
        r##"{
    "type":"object","properties":{"x":{"$ref":"#/$defs/S","format":"hostname",
      "pattern":"^127"}},
    "required":["x"],"additionalProperties":false,
    "$defs":{"S":{"type":"string","format":"ipv4"}}}"##,
        true,
    );
    assert!(accepts(&formats, r#"{"x":"127.0.0.1"}"#));
    assert!(!accepts(&formats, r#"{"x":"192.168.1.1"}"#));
    assert!(!accepts(&formats, r#"{"x":"127.example"}"#));
}

#[test]
fn mixed_enum_values() {
    // An untyped member can hold a string in one enum value and a number in
    // another; each must stay reachable whatever the enum order.
    for values in [r#"[{"x":"a"},{"x":1}]"#, r#"[{"x":1},{"x":"a"}]"#] {
        let mut schema = parse(
            r#"{"type":"object","properties":{"x":{"anyOf":[
              {"type":"string"},{"type":"integer"}]}},"required":["x"],
              "additionalProperties":false}"#,
        );
        schema.set("enum", parse(values));
        let grammar = JsonConstraint::compile(&schema, true).unwrap();
        assert!(accepts(&grammar, r#"{"x":"a"}"#));
        assert!(accepts(&grammar, r#"{"x":1}"#));
        assert!(!accepts(&grammar, r#"{"x":2}"#));
    }
    let list = compile(
        r#"{"type":"object","properties":{"l":{"type":"array","items":{
          "anyOf":[{"type":"string"},{"type":"number"}]},"enum":[["a",1]]}},
          "required":["l"],"additionalProperties":false}"#,
        true,
    );
    assert!(accepts(&list, r#"{"l":["a",1]}"#));
}

/// Response formats follow llama.cpp: objects that declare properties stay
/// closed unless `additionalProperties` is `true` or a schema, and objects
/// without properties admit any keys. Tool schemas keep the closed contract.
#[test]
fn open_response_objects() {
    let _serial = serial();
    let response = |schema: &Value, strict: bool| JsonConstraint::compile_response(schema, strict);
    let person = parse(
        r#"{"type":"object","properties":{
          "name":{"type":"string"},
          "born":{"type":"integer","description":"birth year"}
        },"required":["name","born"]}"#,
    );
    // Compiling the open form first must not leak into the closed cache entry.
    let implicit = response(&person, true).unwrap();
    assert!(Arc::ptr_eq(&implicit, &response(&person, true).unwrap()));
    assert!(JsonConstraint::compile(&person, true).is_err());
    assert!(JsonConstraint::compile(&person, false).is_err());
    assert!(accepts(&implicit, r#"{"name":"Nostradamus","born":1503}"#));
    for invalid in [r#"{"name":"a","born":1,"occupation":"seer"}"#, r#"{"name":"a"}"#] {
        assert!(!accepts(&implicit, invalid), "{invalid}");
    }

    let mut extensible = person.clone();
    extensible.set("additionalProperties", Value::Bool(true));
    let open = response(&extensible, true).unwrap();
    for valid in [
        r#"{"name":"Nostradamus","born":1503}"#,
        r#"{"name":"a","born":1,"occupation":"seer"}"#,
        r#"{ "name" : "a" , "born" : 1 , "x" : [1,{"y":null}], "z" : true }"#,
    ] {
        assert!(accepts(&open, valid), "{valid}");
    }
    for invalid in [
        r#"{"name":"a"}"#,
        r#"{"name":"a","born":"1503"}"#,
        r#"{"name":"a","born":1,"name":"b"}"#,
        r#"{"name":"a","born":1,"born":2}"#,
        r#"{"name":"a","born":1,}"#,
        r#"{"name":"a","born":1,"x":}"#,
    ] {
        assert!(!accepts(&open, invalid), "{invalid}");
    }

    let nested = response(
        &parse(
            r#"{"type":"object","properties":{
              "items":{"type":"array","minItems":1,"items":{
                "type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}},
              "closed":{"type":"object","properties":{"a":{"type":"boolean"}},
                "required":["a"],"additionalProperties":false},
              "typed":{"type":"object","properties":{},"additionalProperties":{"type":"integer"}},
              "explicit":{"type":"object","properties":{},"additionalProperties":true},
              "any":{"type":"object"}
            },"required":["items","closed","typed","explicit","any"]}"#,
        ),
        true,
    )
    .unwrap();
    assert!(accepts(
        &nested,
        r#"{"items":[{"id":1}],"closed":{"a":true},"typed":{"n":2},"explicit":{"k":[]},"any":{"m":{}}}"#
    ));
    for invalid in [
        r#"{"items":[{"id":1,"note":"x"}],"closed":{"a":true},"typed":{},"explicit":{},"any":{}}"#,
        r#"{"items":[{"id":1}],"closed":{"a":true,"b":1},"typed":{},"explicit":{},"any":{}}"#,
        r#"{"items":[{"id":1}],"closed":{"a":true},"typed":{"n":"2"},"explicit":{},"any":{}}"#,
        r#"{"items":[{"note":"x"}],"closed":{"a":true},"typed":{},"explicit":{},"any":{}}"#,
        r#"{"items":[{"id":1}],"closed":{"a":true},"typed":{},"explicit":{},"any":{},"more":1}"#,
    ] {
        assert!(!accepts(&nested, invalid), "{invalid}");
    }

    // Closed schemas compile to the same language with or without the rule.
    let closed = parse(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},
          "required":["a"],"additionalProperties":false}"#,
    );
    for text in [r#"{"a":1}"#, r#"{"a":1,"b":false}"#, r#"{"a":1,"c":0}"#, r#"{"b":true}"#] {
        assert_eq!(
            accepts(&JsonConstraint::compile(&closed, false).unwrap(), text),
            accepts(&response(&closed, false).unwrap(), text),
            "{text}"
        );
    }

    // Only undeclared keys open up: strict requirements, untyped leaves,
    // unsupported keywords and a non-object root remain errors.
    for (input, strict) in [
        (r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#, true),
        (r#"{"type":"object","properties":{"a":{}},"required":["a"]}"#, false),
        (
            r#"{"type":"object","properties":{},"patternProperties":{"x":{"type":"integer"}}}"#,
            false,
        ),
        (r#"{"type":"array","items":{"type":"integer"}}"#, false),
    ] {
        assert!(response(&parse(input), strict).is_err(), "{input}");
    }
}

#[test]
fn primitive_constraints() {
    let _serial = serial();
    // The opening quote and 62 ASCII bytes put the first byte of this UTF-8
    // character at the end of a 64-byte literal chunk (Gufo #1976).
    let prefix = format!("{}🦉", "a".repeat(62));
    let literal = property(&format!(r#"{{"type":"string","const":"{prefix}x"}}"#));
    assert!(accepts(&literal, format!(r#"{{"x":"{prefix}x"}}"#)));
    assert!(!accepts(&literal, format!(r#"{{"x":"{prefix}y"}}"#)));
    let pattern = property(r#"{"type":"string","pattern":"^@[a-zA-Z0-9_]+$","maxLength":6}"#);
    let positive = property(r#"{"type":"number","exclusiveMinimum":0}"#);
    // The 16th decimal is the last one: it must complete the number.
    let mut number_state = positive.start().unwrap();
    for byte in format!("{{\"x\":0.{}", "0".repeat(15)).bytes() {
        number_state = positive.advance(&number_state, byte).unwrap();
    }
    assert!(!number_state.is_empty());
    assert!(positive.advance(&number_state, b'0').unwrap().is_empty());
    let last_digit = positive.advance(&number_state, b'1').unwrap();
    assert!(positive.complete(&positive.advance(&last_digit, b'}').unwrap()));
    for value in [r#""@abc""#, r#""@abc""#, r#""@x_42""#] {
        assert!(accepts(&pattern, x(value)), "{value}");
    }
    for value in [r#""abc""#, r#""@""#, r#""@abcde!""#, r#""@abcdef""#, r#""@a-b""#] {
        assert!(!accepts(&pattern, x(value)), "{value}");
    }
    let unicode = property(r#"{"type":"string","pattern":"^é😀$","minLength":2,"maxLength":2}"#);
    assert!(accepts(&unicode, r#"{"x":"é😀"}"#));
    assert!(!accepts(&unicode, r#"{"x":"é😀"}"#));
    assert!(accepts(&unicode, r#"{"x":"é😀"}"#));
    for prefix in [
        &br#"{"x":"\u"#[..],
        br#"{"x":"\u00e"#,
        "{\"x\":\"é\\uD83D\\uDE0".as_bytes(),
        b"{\"x\":\"\xc3\xa9\xf0\x9f",
    ] {
        assert!(prefix_allowed(&unicode, prefix), "{}", String::from_utf8_lossy(prefix));
    }
    for prefix in [
        &br#"{"x":"\uD800"#[..],
        "{\"x\":\"é\\uD800".as_bytes(),
        "{\"x\":\"é\\uD83D\\uDF".as_bytes(),
        b"{\"x\":\"\xc3\xa9\xf0\x90",
    ] {
        assert!(!prefix_allowed(&unicode, prefix), "{}", String::from_utf8_lossy(prefix));
    }
    assert!(!prefix_allowed(&pattern, r#"{"x":"@\uD800"#));
    let unanchored = property(r#"{"type":"string","pattern":"cat"}"#);
    assert!(accepts(&unanchored, r#"{"x":"😀 cat"}"#));
    let alternatives = property(r#"{"type":"string","pattern":"^a|😀$"}"#);
    assert!(accepts(&alternatives, r#"{"x":"😀"}"#));
    let word = property(r#"{"type":"string","pattern":"^[\\w]+$"}"#);
    assert!(accepts(&word, r#"{"x":"a_Z09"}"#));
    assert!(!accepts(&word, r#"{"x":"é"}"#));
    assert!(!accepts(&word, r#"{"x":"é"}"#));
    let digit = property(r#"{"type":"string","pattern":"^\\d+$"}"#);
    assert!(accepts(&digit, r#"{"x":"123"}"#));
    assert!(!accepts(&digit, r#"{"x":"١"}"#));
    let whitespace = property(r#"{"type":"string","pattern":"^\\s+$"}"#);
    assert!(accepts(&whitespace, r#"{"x":"﻿ \t"}"#));
    assert!(!accepts(&whitespace, r#"{"x":"\u0085"}"#));
    let dot = property(r#"{"type":"string","pattern":"^.$"}"#);
    assert!(accepts(&dot, r#"{"x":"\u000b"}"#));
    assert!(accepts(&dot, r#"{"x":"\u0085"}"#));
    assert!(!accepts(&dot, r#"{"x":"a\n"}"#));
    assert!(!accepts(&dot, r#"{"x":" "}"#));
    let any = property(r#"{"type":"string","pattern":"^[^]$"}"#);
    assert!(accepts(&any, r#"{"x":"\n"}"#));
    let empty = property(r#"{"type":"string","pattern":"^[]*$"}"#);
    assert!(accepts(&empty, r#"{"x":""}"#));
    assert!(!accepts(&empty, r#"{"x":"a"}"#));
    let spaces = property(r#"{"type":"string","pattern":"^[a b]+$"}"#);
    assert!(accepts(&spaces, r#"{"x":"a b"}"#));
    assert!(accepts(&spaces, r#"{"x":"a b"}"#));
    let lengths = property(r#"{"type":"string","minLength":2,"maxLength":2}"#);
    for text in [r#"{"x":"ab"}"#, r#"{"x":"é😀"}"#, r#"{"x":"é😀"}"#, r#"{"x":"\\\""}"#] {
        assert!(accepts(&lengths, text), "{text}");
    }
    for text in [r#"{"x":""}"#, r#"{"x":"a"}"#, r#"{"x":"abc"}"#, r#"{"x":"😀"}"#, r#"{"x":"é😀"}"#]
    {
        assert!(!accepts(&lengths, text), "{text}");
    }
    for text in [
        &br#"{"x":"\uDC00a"}"#[..],
        br#"{"x":"\uD800\u0000a"}"#,
        b"{\"x\":\"\xe0\x80\x80a\"}",
        b"{\"x\":\"\xed\xa0\x80a\"}",
        b"{\"x\":\"\xf4\x90\x80\x80a\"}",
    ] {
        assert!(!accepts(&lengths, text), "{}", String::from_utf8_lossy(text));
    }
    assert!(accepts(&lengths, r#"{"x":"𐏿a"}"#));
    let bounded_alternatives =
        property(r#"{"type":"string","pattern":"^(?:(?:ab){2}|c)$","maxLength":3}"#);
    assert!(accepts(&bounded_alternatives, r#"{"x":"c"}"#));
    assert!(!prefix_allowed(&bounded_alternatives, r#"{"x":"a"#));
    assert!(!prefix_allowed(&bounded_alternatives, r#"{"x":"a"#));
    let lookahead =
        property(r#"{"type":"string","pattern":"^(?=a|c)(?:(?:ab){2}|c)$","maxLength":3}"#);
    assert!(accepts(&lookahead, r#"{"x":"c"}"#));
    assert!(!prefix_allowed(&lookahead, r#"{"x":"a"#));
    assert!(!prefix_allowed(&lookahead, r#"{"x":"a"#));
    let intersection =
        property(r#"{"type":"string","pattern":"^(?:999|127)\\.0\\.0\\.1$","format":"ipv4"}"#);
    assert!(accepts(&intersection, r#"{"x":"127.0.0.1"}"#));
    assert!(!prefix_allowed(&intersection, r#"{"x":"9"#));
    assert!(!prefix_allowed(&intersection, r#"{"x":"9"#));
    let negative = property(r#"{"type":"string","pattern":"^(?!.*bb)[ab]{1,4}$"}"#);
    assert!(accepts(&negative, r#"{"x":"aba"}"#));
    assert!(!prefix_allowed(&negative, r#"{"x":"abb"#));
    let letters = property(r#"{"type":"string","pattern":"^\\p{L}+$","maxLength":3}"#);
    assert!(accepts(&letters, r#"{"x":"é中a"}"#));
    assert!(accepts(&letters, r#"{"x":"é中a"}"#));
    assert!(!accepts(&letters, r#"{"x":"123"}"#));
    let large_repeat =
        property(r#"{"type":"string","pattern":"^(?:a{500}|b{1,500})$","maxLength":3}"#);
    assert!(accepts(&large_repeat, r#"{"x":"bbb"}"#));
    assert!(!prefix_allowed(&large_repeat, r#"{"x":"a"#));
    let bounded_repeat =
        property(r#"{"type":"string","pattern":"^(?:ab)+$","minLength":3,"maxLength":4}"#);
    assert!(accepts(&bounded_repeat, r#"{"x":"abab"}"#));
    assert!(!prefix_allowed(&bounded_repeat, r#"{"x":"ababa"#));
    let bounded_class =
        property(r#"{"type":"string","pattern":"^(?:[^a-c]{4}|x)$","maxLength":3}"#);
    assert!(accepts(&bounded_class, r#"{"x":"x"}"#));
    assert!(!prefix_allowed(&bounded_class, r#"{"x":"y"#));
    let repeated_unicode =
        property(r#"{"type":"string","pattern":"^(?:é😀)+$","minLength":3,"maxLength":4}"#);
    assert!(accepts(&repeated_unicode, r#"{"x":"é😀é😀"}"#));
    let number =
        property(r#"{"type":"number","minimum":-0.4,"exclusiveMaximum":0.5,"multipleOf":0.1}"#);
    for value in ["-0.4", "-0.3", "0", "0.3", "0.40"] {
        assert!(accepts(&number, x(value)), "{value}");
    }
    for value in ["-0.5", "0.31", "0.5", "0.40000000000000001"] {
        assert!(!accepts(&number, x(value)), "{value}");
    }
    let integer = property(r#"{"type":"integer","multipleOf":1.5,"minimum":-12,"maximum":12}"#);
    for value in -14..=14 {
        assert_eq!(
            accepts(&integer, x(&value.to_string())),
            (-12..=12).contains(&value) && value % 3 == 0,
            "{value}"
        );
    }
    for (format, valid, invalid) in [
        ("date", "2024-02-29", "2023-02-29"),
        ("date-time", "2026-09-26T23:30:00+02:00", "2026-09-31T23:30:00Z"),
        ("time", "23:59:01.25Z", "24:00:00Z"),
        ("uuid", "12345678-1234-1234-1234-123456789abc", "1234"),
        ("ipv4", "192.168.1.89", "256.168.1.89"),
        ("ipv6", "2001:db8::1", "1:::2"),
        ("hostname", "example.com", "-example.com"),
        ("email", "name@example.com", "name@bad domain"),
        ("duration", "P1DT2H30M", "PT"),
    ] {
        let grammar = property(&format!(r#"{{"type":"string","format":"{format}"}}"#));
        assert!(accepts(&grammar, x(&format!("\"{valid}\""))), "{format}");
        assert!(!accepts(&grammar, x(&format!("\"{invalid}\""))), "{format}");
    }
}

#[test]
fn integer_bounds_and_recursion() {
    let _serial = serial();
    let scalar = |constraints: &str| property(&format!(r#"{{"type":"integer",{constraints}}}"#));
    for low in -12..=12 {
        for high in low..=12 {
            let grammar = scalar(&format!(r#""minimum":{low},"maximum":{high}"#));
            for number in -15..=15 {
                assert_eq!(
                    accepts(&grammar, x(&number.to_string())),
                    low <= number && number <= high,
                    "{low}..={high}: {number}"
                );
            }
        }
    }
    let exclusive = scalar(r#""exclusiveMinimum":-2,"exclusiveMaximum":3"#);
    for number in -4..=4 {
        assert_eq!(accepts(&exclusive, x(&number.to_string())), -2 < number && number < 3);
    }
    let fractional = scalar(r#""minimum":-1.2,"maximum":2.8"#);
    assert!(accepts(&fractional, "{\"x\":-1}"));
    assert!(accepts(&fractional, "{\"x\":2}"));
    assert!(!accepts(&fractional, "{\"x\":-2}"));
    assert!(!accepts(&fractional, "{\"x\":3}"));
    let large = scalar(r#""exclusiveMinimum":9007199254740992"#);
    assert!(!accepts(&large, "{\"x\":9007199254740992}"));
    assert!(accepts(&large, "{\"x\":9007199254740993}"));
    // An open upper end stops at llama.cpp's 16 digits.
    assert!(accepts(&large, "{\"x\":9999999999999999}"));
    assert!(!accepts(&large, "{\"x\":10000000000000000}"));
    let huge = scalar(r#""minimum":1e20"#);
    assert!(accepts(&huge, "{\"x\":100000000000000000000}"));
    assert!(!accepts(&huge, "{\"x\":99999999999999999999}"));
    assert!(!accepts(&huge, "{\"x\":1000000000000000000000}"));
    let negative = scalar(r#""exclusiveMaximum":-9007199254740992"#);
    assert!(!accepts(&negative, "{\"x\":-9007199254740992}"));
    assert!(accepts(&negative, "{\"x\":-9007199254740993}"));
    let tree = compile(
        r##"{
    "type":"object","properties":{
      "value":{"type":"integer","minimum":1,"maximum":5},
      "children":{"type":"array","items":{"$ref":"#"}}
    },"required":["value","children"],"additionalProperties":false
  }"##,
        true,
    );
    assert!(accepts(&tree, r#"{"value":1,"children":[{"value":5,"children":[]}]}"#));
    assert!(!accepts(&tree, r#"{"value":1,"children":[{"value":6,"children":[]}]}"#));
    let list = compile(
        r##"{
    "type":"object","properties":{"head":{"$ref":"#/$defs/node"}},
    "required":["head"],"additionalProperties":false,"$defs":{
      "node":{"anyOf":[{"type":"null"},{"type":"object",
        "properties":{"next":{"$ref":"#/$defs/node"}},
        "required":["next"],"additionalProperties":false}]}
    }
  }"##,
        true,
    );
    assert!(accepts(&list, r#"{"head":{"next":{"next":null}}}"#));
}

#[test]
fn token_masks() {
    let _serial = serial();
    let pieces: &[&[u8]] = &[
        b"{\"x\":",
        b"true",
        b"false",
        b"}",
        b"INVALID",
        b"",
        b"{\"x\":\"",
        b"\xe2\x94",
        b"\x8c",
        b"\"}",
        b"false}BAD",
        b"false}",
        b"<think>",
        b"{\"x\":[",
        b",",
        b"]}",
    ];
    let vocabulary = vocabulary(pieces, 5);
    let constraint = TokenConstraint::new(JsonConstraint::object().unwrap(), vocabulary.clone());
    let grammar = constraint.grammar().clone();
    let mut state = grammar.start().unwrap();
    let mask = constraint.allowed(&state).unwrap();
    assert!(mask[0] && mask[6] && !mask[4] && !mask[5] && !mask[12]);
    state = vocabulary.accept(&grammar, &state, 6).unwrap();
    assert!(constraint.allowed(&state).unwrap()[12]);
    assert!(constraint.allowed(&state).unwrap()[7]);
    state = vocabulary.accept(&grammar, &state, 7).unwrap();
    assert!(constraint.allowed(&state).unwrap()[8]);
    assert!(!constraint.allowed(&state).unwrap()[9]);
    state = vocabulary.accept(&grammar, &state, 8).unwrap();
    state = vocabulary.accept(&grammar, &state, 9).unwrap();
    let mask = constraint.allowed(&state).unwrap();
    for (i, &allowed) in mask.iter().enumerate() {
        assert_eq!(allowed, i == 5, "token {i}");
    }
    // A stop token keeps a complete state; other tokens need admitted bytes.
    assert_eq!(vocabulary.accept(&grammar, &state, 5).unwrap(), state);
    assert!(vocabulary.accept(&grammar, &state, 3).is_err());
    let start = grammar.start().unwrap();
    assert!(vocabulary.accept(&grammar, &start, 4).is_err());
}

#[test]
fn string_mask_cache() {
    let _serial = serial();
    let pieces: &[&[u8]] = &[
        b"{\"x\":\"",
        b"a",
        b"abcdef",
        b"\"}",
        b"\\u0061",
        b"\\uD83D\\uDE00",
        b"\xc2",
        b"\x80",
        b"a\"}",
        b"",
    ];
    let vocabulary = vocabulary(pieces, pieces.len() - 1);
    for pattern in [false, true] {
        let mut schema = parse(
            r#"{
      "type":"object","properties":{"x":{
        "type":"string","minLength":1,"maxLength":48}},
      "required":["x"],"additionalProperties":false}"#,
        );
        if pattern {
            schema.member_mut("properties").member_mut("x").set("pattern", "^[a-z]+$");
        }
        let constraint = TokenConstraint::new(
            JsonConstraint::compile(&schema, true).unwrap(),
            vocabulary.clone(),
        );
        let grammar = constraint.grammar().clone();
        let at = |count: usize| -> State {
            let mut state = vocabulary.accept(&grammar, &grammar.start().unwrap(), 0).unwrap();
            for _ in 0..count {
                state = vocabulary.accept(&grammar, &state, 1).unwrap();
            }
            state
        };
        let (one, five) = (at(1), at(5));
        assert_ne!(one, five);
        assert!(Arc::ptr_eq(
            &constraint.allowed(&one).unwrap(),
            &constraint.allowed(&five).unwrap()
        ));
        let near = at(47);
        let mask = constraint.allowed(&near).unwrap();
        assert!(mask[1] && !mask[2] && mask[3] && mask[4], "pattern {pattern}");
        assert_eq!(mask[5], !pattern);
        assert!(!mask[9]);
        let last = vocabulary.accept(&grammar, &near, 4).unwrap();
        let full = constraint.allowed(&last).unwrap();
        assert!(!full[1] && !full[2] && full[3] && !full[4]);
        if !pattern {
            let partial = vocabulary.accept(&grammar, &near, 6).unwrap();
            assert!(constraint.allowed(&partial).unwrap()[7]);
            assert!(!constraint.allowed(&partial).unwrap()[3]);
            let partial = vocabulary.accept(&grammar, &partial, 7).unwrap();
            assert_eq!(*constraint.allowed(&partial).unwrap(), *full);
        }
    }
    {
        let constraint = TokenConstraint::new(
            compile(
                r#"{
      "type":"object","properties":{"x":{"type":"string","minLength":48,
      "maxLength":96}},"required":["x"],"additionalProperties":false}"#,
                true,
            ),
            vocabulary.clone(),
        );
        let grammar = constraint.grammar().clone();
        let mut state = vocabulary.accept(&grammar, &grammar.start().unwrap(), 0).unwrap();
        let empty = constraint.allowed(&state).unwrap();
        for _ in 0..16 {
            state = vocabulary.accept(&grammar, &state, 1).unwrap();
        }
        assert!(Arc::ptr_eq(&constraint.allowed(&state).unwrap(), &empty));
        assert!(!empty[3] && !empty[8]);
        for _ in 16..47 {
            state = vocabulary.accept(&grammar, &state, 1).unwrap();
        }
        let near = constraint.allowed(&state).unwrap();
        assert!(!Arc::ptr_eq(&near, &empty) && !near[3] && near[8]);
        state = vocabulary.accept(&grammar, &state, 1).unwrap();
        assert!(constraint.allowed(&state).unwrap()[3]);
    }
    // Character limits count Unicode scalars, not escaped bytes, and do not
    // impose the old 64 KiB serialized-prefix ceiling.
    let mut schema = parse(
        r#"{
    "type":"object","properties":{"x":{"type":"string","minLength":70000,
    "maxLength":70000}},"required":["x"],"additionalProperties":false}"#,
    );
    let grammar = JsonConstraint::compile(&schema, true).unwrap();
    let content = "a".repeat(69999) + "\\uD83D\\uDE00";
    assert!(accepts(&grammar, format!("{{\"x\":\"{content}\"}}")));
    assert!(!accepts(&grammar, format!("{{\"x\":\"{content}a\"}}")));
    // Large minLength must not require one allocated DFA frontier per
    // character.
    let x = schema.member_mut("properties").member_mut("x");
    x.set("pattern", "^(?:ab)+$");
    x.set("minLength", 1_048_575);
    x.set("maxLength", 1_048_576);
    let grammar = JsonConstraint::compile(&schema, true).unwrap();
    assert!(!grammar.start().unwrap().is_empty());
}

/// Consecutive strings with the same pattern share one DFA only under the
/// same bound: each keeps its own lengths, and another pattern compiles its
/// own.
#[test]
fn repeated_string_predicates() {
    let _serial = serial();
    let grammar = compile(
        r#"{
    "type": "object",
    "properties": {
      "a": {"type": "string", "pattern": "^a+$", "maxLength": 2},
      "b": {"type": "string", "pattern": "^a+$", "minLength": 2, "maxLength": 2},
      "c": {"type": "string", "pattern": "^a+$", "maxLength": 3},
      "d": {"type": "string", "pattern": "^b+$", "maxLength": 3}
    },
    "required": ["a", "b", "c", "d"],
    "additionalProperties": false
  }"#,
        true,
    );
    assert!(accepts(&grammar, r#"{"a":"a","b":"aa","c":"aaa","d":"bbb"}"#));
    assert!(!accepts(&grammar, r#"{"a":"a","b":"a","c":"aaa","d":"bbb"}"#));
    assert!(!accepts(&grammar, r#"{"a":"a","b":"aaa","c":"aaa","d":"bbb"}"#));
    assert!(!accepts(&grammar, r#"{"a":"a","b":"aa","c":"aaaa","d":"bbb"}"#));
    assert!(!accepts(&grammar, r#"{"a":"a","b":"aa","c":"aaa","d":"aaa"}"#));
}

#[test]
fn unsupported_patterns() {
    let _serial = serial();
    for pattern in [r"(a)\1", "(?<=a)b", "(?i)a", "(?:(?=a)a)*", r"\_", r"\01"] {
        let mut schema = parse(
            r#"{
      "type":"object","properties":{"x":{"type":"string"}},
      "required":["x"],"additionalProperties":false}"#,
        );
        schema.member_mut("properties").member_mut("x").set("pattern", pattern);
        assert!(
            matches!(JsonConstraint::compile(&schema, true), Err(SchemaError::Invalid(_))),
            "{pattern}"
        );
    }
}

/// Every request starts at the initial state: argument masks of a native
/// call must not evict its mask and force another full-vocabulary
/// traversal on a warm cache hit.
#[test]
fn native_request_mask_reuse() {
    let _serial = serial();
    let arguments = JsonConstraint::tool_parameters(
        &parse(
            r#"{
    "type":"object","properties":{"value":{"type":"string"}},
    "required":["value"],"additionalProperties":false}"#,
        ),
        false,
        ToolFormat::Qwen,
    )
    .unwrap()
    .unwrap();
    let grammar = JsonConstraint::with_tools(
        None,
        vec![("record".into(), arguments)],
        false,
        true,
        ToolFormat::Qwen,
    )
    .unwrap()
    .unwrap();
    let vocabulary = Arc::new(
        ConstraintVocabulary::new(129, |id| {
            Ok(Piece { text: if id == 128 { Vec::new() } else { vec![id as u8] }, stop: id == 128 })
        })
        .unwrap(),
    );
    let binding = TokenConstraint::new(grammar.clone(), vocabulary);
    let initial = grammar.start().unwrap();
    let first = binding.allowed(&initial).unwrap();
    let mut state = initial.clone();
    for &byte in b"<tool_call>\n<function=record>\n<parameter=value>\nalpha\n\
                   </parameter>\n</function>\n</tool_call>"
    {
        state = grammar.advance(&state, byte).unwrap();
        assert!(!state.is_empty());
        binding.allowed(&state).unwrap();
    }
    assert!(grammar.complete(&state));
    assert!(Arc::ptr_eq(&binding.allowed(&initial).unwrap(), &first));
}

#[test]
fn reasoning_and_tool_constraints() {
    let _serial = serial();
    let plain = JsonConstraint::object().unwrap();
    let grammar = JsonConstraint::with_reasoning(plain.clone());
    assert!(Arc::ptr_eq(&grammar, &JsonConstraint::with_reasoning(plain.clone())));
    assert!(accepts(&grammar, "Think freely <tool_call> and <think>.</think>{\"x\":1}"));
    assert!(accepts(&grammar, "</think>{\"x\":\"</think>\"}"));
    assert!(!accepts(&grammar, "thinking only"));
    assert!(!accepts(&grammar, "</think>not JSON"));
    let binding = TokenConstraint::new(
        grammar.clone(),
        vocabulary(&[b"thinking", b"</thi", b"nk>{\"x\":", b"true}", b"nk>INVALID", b""], 5),
    );
    let mask = binding.allowed(&grammar.start().unwrap()).unwrap();
    assert!(!mask[5]);
    let mut state = grammar.start().unwrap();
    for token in [0, 1] {
        state = binding.vocabulary().accept(&grammar, &state, token).unwrap();
    }
    let mask = binding.allowed(&state).unwrap();
    assert!(mask[2] && !mask[4] && !mask[5]);
    for token in [2, 3] {
        state = binding.vocabulary().accept(&grammar, &state, token).unwrap();
    }
    assert!(binding.allowed(&state).unwrap()[5]);
    let tool = compile(
        r#"{
    "type":"object","properties":{"value":{"type":"integer","minimum":1,"maximum":5}},
    "required":["value"],"additionalProperties":false}"#,
        true,
    );
    let mixed = JsonConstraint::with_tools(
        Some(plain.clone()),
        vec![
            ("score".into(), tool.clone()),
            ("rating".into(), tool.clone()),
            ("metadata".into(), plain.clone()),
        ],
        false,
        false,
        ToolFormat::Json,
    )
    .unwrap()
    .unwrap();
    assert!(accepts(&mixed, "{\"final\":true}"));
    assert!(accepts(&mixed, r#"<tool_call>{"name":"score","arguments":{"value":3}}</tool_call>"#));
    assert!(!accepts(&mixed, r#"<tool_call>{"name":"score","arguments":{"value":6}}</tool_call>"#));
    assert!(!accepts(
        &mixed,
        r#"<tool_call>{"name":"unknown","arguments":{"value":3}}</tool_call>"#
    ));
    assert!(accepts(&mixed, r#"<tool_call>{"name":"rating","arguments":{"value":4}}</tool_call>"#));
    assert!(!accepts(
        &mixed,
        r#"<tool_call>{"name":"rating","arguments":{"value":0}}</tool_call>"#
    ));
    assert!(accepts(
        &mixed,
        r#"<tool_call>{"name":"metadata","arguments":{"extra":true}}</tool_call>"#
    ));
    let required = JsonConstraint::with_tools(
        Some(plain.clone()),
        vec![("score".into(), tool.clone())],
        true,
        false,
        ToolFormat::Json,
    )
    .unwrap()
    .unwrap();
    assert!(!accepts(&required, "{\"final\":true}"));
    assert!(accepts(
        &JsonConstraint::with_reasoning(required),
        r#"Use the scoring tool.</think><tool_call>{"name":"score","arguments":{"value":3}}</tool_call>"#
    ));
    let automatic = JsonConstraint::with_tools(
        None,
        vec![("score".into(), tool.clone())],
        false,
        true,
        ToolFormat::Json,
    )
    .unwrap()
    .unwrap();
    let call = r#"<tool_call>{"name":"score","arguments":{"value":3}}</tool_call>"#;
    assert!(accepts(&automatic, "Ordinary prose."));
    assert!(accepts(&automatic, format!("First: {call}\n{call}")));
    assert!(!accepts(
        &automatic,
        r#"First: <tool_call>{"name":"score","arguments":{"value":6}}</tool_call>"#
    ));
    assert!(!accepts(&automatic, r#"<tool_call>{"name":"other","arguments":{}}</tool_call>"#));
    let single = JsonConstraint::with_tools(
        None,
        vec![("score".into(), tool.clone())],
        true,
        false,
        ToolFormat::Json,
    )
    .unwrap()
    .unwrap();
    assert!(accepts(&single, call));
    assert!(!accepts(&single, "Ordinary prose."));
    assert!(!accepts(&single, format!("{call}{call}")));
    // A native call header also ends the reasoning; quoted and fenced
    // mentions of it stay reasoning.
    for format in [ToolFormat::Qwen, ToolFormat::DeepSeek] {
        let qwen = format == ToolFormat::Qwen;
        let arguments = JsonConstraint::tool_parameters(
            &parse(
                r#"{
      "type":"object","properties":{"value":{"type":"string","const":"42"}},
      "required":["value"],"additionalProperties":false}"#,
            ),
            true,
            format,
        )
        .unwrap()
        .unwrap();
        let native = if qwen {
            "<tool_call>\n<function=record>\n<parameter=value>\n42\n\
             </parameter>\n</function>\n</tool_call>"
        } else {
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n\
             <｜DSML｜parameter name=\"value\" string=\"true\">42\
             </｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
        };
        for required in [false, true] {
            let native_grammar = JsonConstraint::with_reasoning(
                JsonConstraint::with_tools(
                    None,
                    vec![("record".into(), arguments.clone())],
                    required,
                    false,
                    format,
                )
                .unwrap()
                .unwrap(),
            );
            assert!(accepts(&native_grammar, format!("Read the file.\n\n{native}")));
            assert!(accepts(
                &native_grammar,
                format!("A literal <tool_call> is data.</think>{native}")
            ));
            assert!(accepts(
                &native_grammar,
                format!("Example:\n```xml\n{native}\n```\nNow call it.</think>{native}")
            ));
            assert!(accepts(&native_grammar, format!("Example: ``{native}``.</think>{native}")));
            // A call glued to a closing fence is a call, constrained like
            // any.
            assert!(accepts(&native_grammar, format!("Example:\n```xml\nx\n```{native}")));
            let invalid_glued = native.replacen("42", "43", 1);
            assert!(!accepts(&native_grammar, format!("Example:\n```xml\nx\n```{invalid_glued}")));
            let invalid = native.replacen("42", "43", 1);
            assert!(!accepts(&native_grammar, format!("Read the file.\n\n{invalid}")));
            // The fast reasoning mask agrees with scalar grammar evaluation,
            // including partial and overlapping markers, quoted headers, and
            // tokens that cross from reasoning into invalid tool output.
            let (closed, closed_invalid, quoted) = (
                format!("</think>{native}"),
                format!("</think>{invalid}"),
                format!("``{native}``"),
            );
            let texts: [&str; 15] = [
                "word",
                "\n",
                "`",
                "~~~\n",
                "<",
                "</think>",
                "think>",
                "tool_call>\n<function=record>",
                native,
                &invalid,
                &closed,
                &closed_invalid,
                &quoted,
                "<tool_call>\n<tool_call>\n<function=",
                "",
            ];
            let pieces: Vec<(String, bool)> = texts
                .into_iter()
                .map(|text| (text.to_owned(), false))
                .chain([(String::new(), true)])
                .collect();
            let vocabulary = ConstraintVocabulary::new(pieces.len() as u32, |id| {
                let (text, stop) = &pieces[id as usize];
                Ok(Piece { text: text.as_bytes().to_vec(), stop: *stop })
            })
            .unwrap();
            let (open_quote, after_call) =
                (format!("``{native}"), format!("Read the file.\n\n{native}"));
            let prefixes: [&str; 11] = [
                "",
                "Read the file.\n\n",
                "Example: `literal ",
                "```xml\n",
                "<",
                "</",
                "<tool_call>\n<",
                "~~~\n",
                &open_quote,
                "</think>",
                &after_call,
            ];
            for prefix in prefixes {
                let mut checked = native_grammar.start().unwrap();
                for &byte in prefix.as_bytes() {
                    checked = native_grammar.advance(&checked, byte).unwrap();
                }
                assert!(!checked.is_empty(), "{prefix:?}");
                let mask = vocabulary.allowed(&native_grammar, &checked).unwrap();
                for id in 0..pieces.len() as u32 {
                    assert_eq!(
                        mask[id as usize],
                        vocabulary.allows(&native_grammar, &checked, id).unwrap(),
                        "{format:?} required={required} {prefix:?} {:?}",
                        pieces[id as usize]
                    );
                }
            }
            assert_eq!(accepts(&native_grammar, "Reasoning only."), !required);
            let mut state = native_grammar.start().unwrap();
            for &byte in b"Read the file.\n\n" {
                state = native_grammar.advance(&state, byte).unwrap();
            }
            let checkpoint = state.clone();
            for &byte in native.as_bytes() {
                state = native_grammar.advance(&state, byte).unwrap();
            }
            assert!(native_grammar.complete(&state));
            state = checkpoint;
            for &byte in format!("</think>{native}").as_bytes() {
                state = native_grammar.advance(&state, byte).unwrap();
            }
            assert!(native_grammar.complete(&state));
        }
    }
    assert!(
        JsonConstraint::with_tools(Some(plain.clone()), Vec::new(), true, false, ToolFormat::Json)
            .unwrap()
            .is_some_and(|same| Arc::ptr_eq(&same, &plain)),
        "no tools leave the answer grammar"
    );
    let tool_vocabulary = vocabulary(
        &[
            b"Hello ",
            b"<tool_",
            b"call>{\"name\":\"score\",\"arguments\":{\"value\":",
            b"3}}</tool_call>",
            b"6}}</tool_call>",
            b"",
        ],
        5,
    );
    let mut state = automatic.start().unwrap();
    let allowed = tool_vocabulary.allowed(&automatic, &state).unwrap();
    assert!(allowed[0] && allowed[1] && allowed[5]);
    for token in [0, 1, 2] {
        state = tool_vocabulary.accept(&automatic, &state, token).unwrap();
    }
    let allowed = tool_vocabulary.allowed(&automatic, &state).unwrap();
    assert!(allowed[3] && !allowed[4] && !allowed[5]);
    let abandoned = state.clone();
    state = tool_vocabulary.accept(&automatic, &state, 3).unwrap();
    assert!(tool_vocabulary.allowed(&automatic, &state).unwrap()[5]);
    assert_eq!(tool_vocabulary.allowed(&automatic, &abandoned).unwrap(), allowed);

    let ready = Barrier::new(8);
    let concurrent: Vec<Arc<JsonConstraint>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    ready.wait();
                    let tools = JsonConstraint::with_tools(
                        Some(plain.clone()),
                        vec![("concurrent".into(), tool.clone())],
                        true,
                        false,
                        ToolFormat::Json,
                    )
                    .unwrap()
                    .unwrap();
                    JsonConstraint::with_reasoning(tools)
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    for grammar in &concurrent {
        assert!(Arc::ptr_eq(grammar, &concurrent[0]));
        assert!(accepts(
            grammar,
            r#"Think.</think><tool_call>{"name":"concurrent","arguments":{"value":3}}</tool_call>"#
        ));
    }
}

#[test]
fn prompts_describe_the_constraint() {
    let _serial = serial();
    assert_eq!(
        JsonConstraint::object().unwrap().prompt(),
        "Respond with a single valid JSON object."
    );
    let schema = r#"{"type":"object","properties":{"a":{"type":"number","minimum":1e2}},"additionalProperties":false}"#;
    assert_eq!(
        compile(schema, false).prompt(),
        "Respond with a single JSON object matching this JSON Schema:\n\
         {\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":100}},\"additionalProperties\":false}"
    );
}

/// The sampler halves of `TestTokensAndSampling` and
/// `TestReasoningConstraint`: masks apply before every filter, tentative
/// copies keep their own grammar state, and greedy constrained sampling
/// matches a pre-masked control with every penalty.
#[test]
fn constrained_sampling() {
    let _serial = serial();
    // The C++ incomplete constraint (no grammar or vocabulary) cannot be
    // built: both are required, and an empty vocabulary is refused.
    assert!(ConstraintVocabulary::new(0, |_| Ok(Piece { text: Vec::new(), stop: false })).is_err());
    let pieces: &[&[u8]] = &[
        b"{\"x\":",
        b"true",
        b"false",
        b"}",
        b"INVALID",
        b"",
        b"{\"x\":\"",
        b"\xe2\x94",
        b"\x8c",
        b"\"}",
        b"false}BAD",
        b"false}",
        b"<think>",
        b"{\"x\":[",
        b",",
        b"]}",
    ];
    let vocabulary = vocabulary(pieces, 5);
    let constraint =
        Arc::new(TokenConstraint::new(JsonConstraint::object().unwrap(), vocabulary.clone()));
    let grammar = constraint.grammar().clone();
    let constrained =
        |config: SamplingConfig| SamplingConfig { constraint: Some(constraint.clone()), ..config };
    let mut sampler = SamplerState::new(
        constrained(SamplingConfig {
            temperature: 0.5,
            top_p: 0.8,
            seed: 42,
            ..SamplingConfig::default()
        }),
        &[],
    )
    .unwrap();
    sampler.accept(0).unwrap();
    let mut logits = vec![f32::NEG_INFINITY; pieces.len()];
    logits[1] = 0.0;
    logits[2] = -1.0;
    // An invalid high-logit token must not affect the top-p support, nor
    // a valid prefix with an invalid suffix in the same token.
    logits[4] = 100.0;
    logits[10] = 101.0;
    let distribution = sampler.distribution(&logits).unwrap();
    assert_eq!(distribution.entries().len(), 1);
    assert_eq!(distribution.probability(1), 1.0);
    assert_eq!(distribution.probability(4), 0.0);
    let before = sampler.clone();
    let mut tentative = sampler.clone();
    tentative.accept(1).unwrap();
    tentative.accept(3).unwrap();
    logits[5] = 0.0;
    assert_eq!(tentative.sample(&logits).unwrap(), 5);
    assert_eq!(before.distribution(&logits).unwrap().probability(1), 1.0);
    assert_eq!(sampler.sample_residual(&logits, &[4], &[1.0]).unwrap(), 1);
    assert!(!sampler.config().can_use_unmodified_argmax());
    let mut greedy = SamplerState::new(constrained(SamplingConfig::default()), &[]).unwrap();
    greedy.accept(0).unwrap();
    assert_eq!(greedy.sample(&logits).unwrap(), 1);
    assert!(!greedy.config().can_use_unmodified_argmax());
    assert!(greedy.without_constraint().config().can_use_unmodified_argmax());

    // An independent pre-masked control for the allocation-free constrained
    // argmax: negative logits, ties, excluded nonfinite values, penalties.
    for penalties in [false, true] {
        let base = SamplingConfig {
            repeat_penalty: if penalties { 1.2 } else { 1.0 },
            frequency_penalty: if penalties { 0.3 } else { 0.0 },
            presence_penalty: if penalties { 0.5 } else { 0.0 },
            ..SamplingConfig::default()
        };
        let generated: [TokenId; 3] = [13, 1, 14];
        let mut subject = SamplerState::new(constrained(base.clone()), &[1, 1]).unwrap();
        subject.accept_tokens(&generated).unwrap();
        let mut control = SamplerState::new(base, &[1, 1]).unwrap();
        control.accept_tokens(&generated).unwrap();
        let mut state: State = grammar.start().unwrap();
        for token in generated {
            state = vocabulary.accept(&grammar, &state, token).unwrap();
        }
        let allowed = constraint.allowed(&state).unwrap();
        for score in [-3.0f32, 0.0, 1.0] {
            let mut logits = vec![f32::INFINITY; pieces.len()];
            logits[1] = score;
            logits[2] = score;
            logits[4] = f32::NAN;
            let masked: Vec<f32> = logits
                .iter()
                .zip(allowed.iter())
                .map(|(&logit, &allowed)| if allowed { logit } else { f32::NEG_INFINITY })
                .collect();
            let expected = control.sample(&masked).unwrap();
            assert_eq!(subject.sample(&logits).unwrap(), expected);
            assert_eq!(subject.distribution(&logits).unwrap().probability(expected), 1.0);
        }
    }
    let nothing = vec![f32::NEG_INFINITY; pieces.len()];
    assert!(sampler.sample(&nothing).is_err());
    assert!(greedy.sample(&nothing).is_err());

    // Reasoning precedes the JSON answer and admits no stop until it ends.
    let pieces: &[&[u8]] = &[b"thinking", b"</thi", b"nk>{\"x\":", b"true}", b"nk>INVALID", b""];
    let reasoning = JsonConstraint::with_reasoning(JsonConstraint::object().unwrap());
    let binding = Arc::new(TokenConstraint::new(reasoning.clone(), self::vocabulary(pieces, 5)));
    let mut sampler = SamplerState::new(
        SamplingConfig { constraint: Some(binding.clone()), ..SamplingConfig::default() },
        &[],
    )
    .unwrap();
    sampler.accept(0).unwrap();
    sampler.accept(1).unwrap();
    let mut tentative = sampler.clone();
    tentative.accept(2).unwrap();
    tentative.accept(3).unwrap();
    assert!(!binding.allowed(&reasoning.start().unwrap()).unwrap()[5]);
    let mut logits = vec![f32::NEG_INFINITY; pieces.len()];
    logits[4] = 100.0;
    logits[2] = 0.0;
    assert_eq!(sampler.sample(&logits).unwrap(), 2);
    logits[5] = 101.0;
    assert_eq!(tentative.sample(&logits).unwrap(), 5);
}

/// Enum literals spell integers as decimals, so the model is never forced
/// into 1e+05.
#[test]
fn integer_enum_literals_are_decimal() {
    let mut large = parse(
        r#"{"type":"object","properties":{"x":{"type":"integer"}},
          "required":["x"],"additionalProperties":false}"#,
    );
    large.set("enum", parse(r#"[{"x":100000}]"#));
    let grammar = JsonConstraint::compile(&large, true).unwrap();
    assert!(accepts(&grammar, r#"{"x":100000}"#));
}

/// A root `anyOf` of `required` lists makes one of them required beside the
/// common fields, in small and wide native argument lists
/// (`TestNativeToolRequiredAlternatives`).
#[test]
fn native_tool_required_alternatives() {
    let _serial = serial();
    let schema = parse(
        r#"{"type":"object","properties":{
        "path":{"type":"string"},"content":{"type":"string"},
        "markdown":{"type":"string"},"base64":{"type":"string"},
        "name":{"type":"string"},"mime":{"type":"string"}},
        "anyOf":[{"required":["path"]},{"required":["content"]},
                 {"required":["markdown"]},{"required":["base64"]}]}"#,
    );
    let mut named = schema.clone();
    named.set("required", parse(r#"["name"]"#));
    let mut paired = named.clone();
    paired.set("anyOf", parse(r#"[{"required":["path","mime"]},{"required":["markdown"]}]"#));

    for format in [ToolFormat::Qwen, ToolFormat::DeepSeek] {
        let parameter = |name: &str, value: &str| match format {
            ToolFormat::Qwen => format!("<parameter={name}>\n{value}\n</parameter>\n"),
            _ => format!(
                "<｜DSML｜parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜parameter>\n"
            ),
        };
        let path = parameter("path", "/workspace/notes.md");
        let content = parameter("content", "Notes");
        let markdown = parameter("markdown", "# Notes");
        let base64 = parameter("base64", "YWJj");
        let name = parameter("name", "notes.md");
        let mime = parameter("mime", "text/markdown");
        let compile = |schema: &Value| {
            JsonConstraint::tool_parameters(schema, false, format).unwrap().unwrap()
        };
        let grammar = compile(&schema);
        for source in [&path, &content, &markdown, &base64] {
            assert!(accepts(&grammar, source), "{format:?}: {source}");
        }
        assert!(accepts(&grammar, path.clone() + &markdown));
        assert!(accepts(&grammar, markdown.clone() + &path));
        assert!(accepts(&grammar, name.clone() + &path + &mime));
        assert!(!accepts(&grammar, ""));
        assert!(!accepts(&grammar, name.clone() + &mime));
        assert!(!accepts(&grammar, path.clone() + &path));

        let common = compile(&named);
        assert!(accepts(&common, path.clone() + &name));
        assert!(accepts(&common, name.clone() + &content));
        assert!(!accepts(&common, &path));
        assert!(!accepts(&common, &name));

        let multi = compile(&paired);
        assert!(accepts(&multi, mime.clone() + &name + &path));
        assert!(accepts(&multi, name.clone() + &markdown));
        assert!(!accepts(&multi, path.clone() + &name));
        assert!(!accepts(&multi, mime.clone() + &name));

        let mut wide = paired.clone();
        let mut properties = wide.find("properties").unwrap().clone();
        for i in 0..5 {
            properties.set(&format!("extra{i}"), parse(r#"{"type":"string"}"#));
        }
        wide.set("properties", properties);
        let wide = compile(&wide);
        assert!(accepts(&wide, path.clone() + &mime + &name));
        assert!(accepts(&wide, name.clone() + &markdown));
        assert!(!accepts(&wide, name.clone() + &path));
        assert!(!accepts(&wide, &markdown));
    }
}

/// Wide native argument lists keep any order, one use per name and the
/// required members, across the old ten-property cutoff and the bitset word
/// boundary (`TestWideNativeArgumentOrder`).
#[test]
fn wide_native_argument_order() {
    let _serial = serial();
    for format in [ToolFormat::Qwen, ToolFormat::DeepSeek] {
        let parameter = |i: usize, value: &str| match format {
            ToolFormat::Qwen => format!("<parameter=p{i}>\n{value}\n</parameter>\n"),
            _ => format!(
                "<｜DSML｜parameter name=\"p{i}\" string=\"false\">{value}</｜DSML｜parameter>\n"
            ),
        };
        let p = |i: usize| parameter(i, "1");
        for count in [10usize, 11, 12, 16, 24, 65] {
            let properties: Vec<String> = (0..count)
                .map(|i| format!(r#""p{i}":{{"type":"integer","minimum":1,"maximum":9}}"#))
                .collect();
            let schema = |required: &str| {
                parse(&format!(
                    r#"{{"type":"object","properties":{{{}}},"required":[{required}],"additionalProperties":false}}"#,
                    properties.join(",")
                ))
            };
            let compile = |schema: &Value, strict: bool| {
                JsonConstraint::tool_parameters(schema, strict, format).unwrap().unwrap()
            };
            let grammar = compile(&schema(r#""p0""#), false);
            let case = format!("{format:?} {count}");
            assert!(accepts(&grammar, p(0) + &p(count - 1) + &p(4)), "{case}");
            assert!(accepts(&grammar, p(count - 1) + &p(0)), "{case}");
            assert!(!accepts(&grammar, p(count - 1)), "{case}: required p0");
            assert!(!accepts(&grammar, p(0) + &p(0)), "{case}: repeated name");
            assert!(!accepts(&grammar, p(0) + &p(count)), "{case}: unknown name");
            assert!(!accepts(&grammar, p(0) + &parameter(4, "10")), "{case}: bound");
            let optional = compile(&schema(""), false);
            assert!(accepts(&optional, ""), "{case}");
            assert!(accepts(&optional, p(count - 1) + &p(4)), "{case}");
            assert!(!accepts(&optional, p(4) + &p(4)), "{case}");
            // Many required fields stay unordered without 2^N rules.
            let names: Vec<String> = (0..count).rev().map(|i| format!(r#""p{i}""#)).collect();
            let reverse: String = (0..count).rev().map(p).collect();
            let required = compile(&schema(&names.join(",")), true);
            assert!(accepts(&required, &reverse), "{case}: all required, reversed");
            assert!(
                !accepts(&required, &reverse[..reverse.len() - p(0).len()]),
                "{case}: a required member missing"
            );
        }
    }
}

/// Flash-Next wrote `"start_line": 114000...` until the token limit (Gufo
/// #1166). llama.cpp's integral and decimal parts allow at most 16 digits.
#[test]
fn number_digit_limits() {
    let _serial = serial();
    let digits = |count: usize| format!("1{}", "0".repeat(count - 1));
    let fraction = |count: usize| format!("0.{}", "1".repeat(count));
    for schema in [
        r#"{"type":"integer"}"#,
        r#"{"type":"number"}"#,
        r#"{"type":"integer","minimum":1}"#,
        r#"{"type":"number","minimum":0}"#,
        r#"{"type":"integer","maximum":0}"#,
        r#"{"type":"integer","multipleOf":1}"#,
    ] {
        let grammar = property(schema);
        let sign = if schema.contains("maximum") { "-" } else { "" };
        assert!(accepts(&grammar, x(&format!("{sign}{}", digits(16)))), "{schema}");
        assert!(!accepts(&grammar, x(&format!("{sign}{}", digits(17)))), "{schema}");
        if schema.contains("integer") {
            continue;
        }
        assert!(accepts(&grammar, x(&fraction(16))), "{schema}");
        assert!(!accepts(&grammar, x(&fraction(17))), "{schema}");
    }
    // Untyped tool values use the same number rule.
    let untyped = JsonConstraint::tool_parameters(
        &parse(r#"{"type":"object","properties":{"x":{}},"required":["x"]}"#),
        false,
        ToolFormat::Json,
    )
    .unwrap()
    .unwrap();
    assert!(accepts(&untyped, x(&digits(16))));
    assert!(!accepts(&untyped, x(&digits(17))));
    assert!(accepts(&untyped, x(&fraction(16))));
    assert!(!accepts(&untyped, x(&fraction(17))));
    let number = property(r#"{"type":"number"}"#);
    assert!(accepts(&number, x("1e0")));
    assert!(accepts(&number, x(&format!("1E-{}", "9".repeat(16)))));
    assert!(!accepts(&number, x(&format!("1e{}", "9".repeat(17)))));
    assert!(!accepts(&number, x("1e05")));
    // Bounds and multipleOf that need longer values widen the lexeme's caps
    // by one digit past the bound, which leaves room for exclusive bounds.
    let tiny = property(r#"{"type":"number","exclusiveMinimum":0,"maximum":1e-20}"#);
    assert!(accepts(&tiny, x("0.00000000000000000001")));
    assert!(accepts(&tiny, x("0.000000000000000000005")));
    assert!(!accepts(&tiny, x("0.0000000000000000000005")));
    let big = property(r#"{"type":"number","minimum":1e20}"#);
    assert!(accepts(&big, x(&digits(21))));
    assert!(accepts(&big, x(&digits(22))));
    assert!(!accepts(&big, x(&digits(23))));

    let parameters = parse(
        r#"{"type":"object","properties":{
            "files":{"type":"array","items":{"type":"object","properties":{
              "end_line":{"type":"integer"},"path":{"type":"string"},
              "start_line":{"type":"integer"}},"required":["path"]}},
            "revision":{"type":"string"}},"required":["revision","files"]}"#,
    );
    let tool =
        JsonConstraint::tool_parameters(&parameters, false, ToolFormat::Qwen).unwrap().unwrap();
    let prefix = "<parameter=revision>\n866b7e81f59cc7f2597d29295bc9c487f3e3a9b9\n\
                  </parameter>\n<parameter=files>\n\
                  [{\"path\": \"static/index.html\", \"start_line\": ";
    let mut state = tool.start().unwrap();
    for byte in format!("{prefix}{}", digits(16)).bytes() {
        state = tool.advance(&state, byte).unwrap();
    }
    assert!(!state.is_empty());
    assert!(tool.advance(&state, b'0').unwrap().is_empty());
    assert!(accepts(&tool, format!("{prefix}1140}}]\n</parameter>\n")));
}

/// The binding keeps its 128 most recently used masks with their packed
/// bits; a full cache drops the least recently used one, never the initial
/// state's, and a cached bit mask is found without building one
/// (`LookupCachedBitmask`).
#[test]
fn mask_cache_keeps_recent_masks_and_their_bits() {
    let _serial = serial();
    let literal: String = (0..160).map(|i| char::from(b'a' + (i % 26) as u8)).collect();
    let grammar = property(&format!(r#"{{"type":"string","enum":["{literal}"]}}"#));
    let vocabulary = Arc::new(
        ConstraintVocabulary::new(129, |id| {
            Ok(Piece { text: if id == 128 { Vec::new() } else { vec![id as u8] }, stop: id == 128 })
        })
        .unwrap(),
    );
    let binding = TokenConstraint::new(grammar.clone(), vocabulary);
    let initial = grammar.start().unwrap();
    assert!(binding.lookup_cached_bitmask(&initial).is_none());
    let mask = binding.allowed(&initial).unwrap();
    let bits = binding.lookup_cached_bitmask(&initial).unwrap();
    assert_eq!(bits.words.len(), 5);
    assert_eq!(bits.restricts, mask.iter().any(|&allowed| !allowed));
    for (token, &allowed) in mask.iter().enumerate() {
        assert_eq!(bits.words[token / 32] >> (token % 32) & 1 == 1, allowed, "token {token}");
    }
    // One distinct state per byte of the constant.
    let mut states = Vec::new();
    let mut state = initial.clone();
    for &byte in br#"{"x":""#.iter().chain(literal.as_bytes()) {
        state = grammar.advance(&state, byte).unwrap();
        assert!(!state.is_empty());
        states.push(state.clone());
    }
    let states = &states[6..];
    // The initial mask and 127 more fill the cache.
    for state in &states[..127] {
        binding.allowed(state).unwrap();
    }
    assert!(binding.lookup_cached_bitmask(&states[0]).is_some());
    // states[0] is now the most recent; the initial state, the least recent,
    // stays: states[1] goes.
    let last = binding.allowed(&states[127]).unwrap();
    assert!(binding.lookup_cached_bitmask(&states[1]).is_none());
    for state in [&initial, &states[0], &states[2], &states[127]] {
        assert!(binding.lookup_cached_bitmask(state).is_some());
    }
    assert!(Arc::ptr_eq(&binding.allowed(&initial).unwrap(), &mask));
    let bits = binding.lookup_cached_bitmask(&states[127]).unwrap();
    assert!(bits.restricts);
    for (token, &allowed) in last.iter().enumerate() {
        assert_eq!(bits.words[token / 32] >> (token % 32) & 1 == 1, allowed, "token {token}");
    }
}

/// A definition whose union or intersection names itself several times once
/// cost branches^8 visits to classify each parameter's value kinds; a chain of
/// definitions that each name the next several times, reached through a
/// `$ref` or `anyOf` with sibling constraints, once expanded into
/// branches^length intersections. The chains now stop at the intersection
/// budget, which strict compilation reports; non-strict native arguments
/// fall back as other over-budget schemas do. The generous time limit only
/// guards against a hang (`TestRecursiveCombinatorsCompileQuickly`, without
/// its heap bound).
#[test]
fn recursive_combinators_compile_quickly() {
    use std::time::{Duration, Instant};
    let _serial = serial();
    const HANG: Duration = Duration::from_secs(30);
    let formats = [ToolFormat::Json, ToolFormat::Qwen, ToolFormat::DeepSeek];
    let bounded = |schema: &Value| {
        let start = Instant::now();
        for format in formats {
            for strict in [false, true] {
                if JsonConstraint::tool_parameters(schema, strict, format).is_err() {
                    assert!(strict, "{format:?}: only strict compilation fails");
                }
            }
        }
        for strict in [false, true] {
            let _ = JsonConstraint::compile(schema, strict);
        }
        assert!(start.elapsed() < HANG);
    };
    let references = |target: &str, count: usize| {
        (0..count)
            .map(|_| format!(r##"{{"$ref":"#/$defs/{target}"}}"##))
            .collect::<Vec<_>>()
            .join(",")
    };
    for kind in ["allOf", "anyOf", "oneOf"] {
        for branches in [2, 12, 32] {
            bounded(&parse(&format!(
                r##"{{"type":"object","$defs":{{"a":{{"{kind}":[{}]}}}},"properties":{{"x":{{"$ref":"#/$defs/a"}}}}}}"##,
                references("a", branches)
            )));
        }
    }
    const BRANCHES: usize = 16;
    const LENGTH: usize = 6;
    for through_any_of in [false, true] {
        let mut defs = String::new();
        for i in 0..LENGTH {
            defs += &format!(
                r#""d{i}":{{"anyOf":[{}]}},"#,
                references(&format!("d{}", i + 1), BRANCHES)
            );
        }
        defs += &format!(r#""d{LENGTH}":{{"type":"string"}}"#);
        let value = if through_any_of {
            format!(r#"{{"anyOf":[{}],"minLength":1}}"#, references("d0", BRANCHES))
        } else {
            r##"{"$ref":"#/$defs/d0","minLength":1}"##.to_owned()
        };
        let schema = parse(&format!(
            r#"{{"type":"object","$defs":{{{defs}}},"properties":{{"x":{value}}},"required":["x"],"additionalProperties":false}}"#
        ));
        let start = Instant::now();
        if !through_any_of {
            let _ = JsonConstraint::tool_parameters(&schema, false, ToolFormat::Qwen);
        }
        let Err(error) = JsonConstraint::compile(&schema, true) else { panic!("over budget") };
        assert_eq!(
            error.to_string(),
            "JSON Schema: schema intersection exceeds its resource budget"
        );
        assert!(start.elapsed() < HANG);
    }
}

/// tool_choice "none" after earlier calls: text, never the call marker, also
/// across tokens; reasoning may still mention it. A strict reasoning close,
/// an end literal and a required opener shape the banned answer
/// (`TestToolChoiceNoneForbidsCalls`).
#[test]
fn tool_choice_none_forbids_calls() {
    let _serial = serial();
    for format in [ToolFormat::Json, ToolFormat::Qwen, ToolFormat::DeepSeek] {
        let grammar = JsonConstraint::without_tools(format, "").unwrap();
        let marker =
            if format == ToolFormat::DeepSeek { "<｜DSML｜tool_calls>" } else { "<tool_call>" };
        assert!(Arc::ptr_eq(&grammar, &JsonConstraint::without_tools(format, "").unwrap()));
        assert!(accepts(&grammar, ""));
        assert!(accepts(&grammar, "It is sunny in Prague."));
        assert!(accepts(&grammar, "<tool_resp> and <tool_cal are text."));
        assert!(accepts(&grammar, &marker.as_bytes()[..marker.len() - 1]));
        assert!(!accepts(&grammar, marker));
        assert!(!accepts(&grammar, format!("Calling it:\n{marker}\n<function=f>")));
        assert!(!accepts(&grammar, format!("<<{marker}")));
        let thinking = JsonConstraint::with_reasoning(grammar);
        assert!(accepts(&thinking, format!("I would use {marker} here.</think>No.")));
        assert!(!accepts(&thinking, format!("Plan.</think>{marker}")));
    }
    let syntax = ToolFormat::Qwen.syntax().unwrap();
    let without = || JsonConstraint::without_tools_syntax(syntax, "").unwrap();
    assert!(Arc::ptr_eq(&without(), &without()));
    assert!(!accepts(&without(), "x<tool_call>"));
    // A strict close: once its first `strict` bytes are written, the rest
    // must follow (Inkling's text block framing after <|end_message|>).
    let strict = JsonConstraint::with_reasoning_strict(without(), "</t><b>", "", 4, false).unwrap();
    assert!(accepts(&strict, "a </b> <</t><b>Answer."));
    assert!(accepts(&strict, "plan</t><b>"));
    assert!(!accepts(&strict, "plan</t>x"));
    assert!(!accepts(&strict, "plan</t><c>"));
    assert!(!accepts(&strict, "plan</t><b><tool_call>"));
    let loose = JsonConstraint::with_reasoning_markup(without(), "</t><b>", "").unwrap();
    assert!(accepts(&loose, "plan</t>x</t><b>Answer."));
    // An end literal: the text stops there, and the marker stays banned
    // across the shared "<" prefix of both.
    let ended = JsonConstraint::without_tools_syntax(syntax, "<end>").unwrap();
    assert!(Arc::ptr_eq(&ended, &JsonConstraint::without_tools_syntax(syntax, "<end>").unwrap()));
    assert!(!Arc::ptr_eq(&ended, &without()));
    assert!(accepts(&ended, "Answer <en <tool_cal text.<end>"));
    assert!(accepts(&ended, "Answer without an end."));
    assert!(!accepts(&ended, "Answer.<end>More"));
    assert!(!accepts(&ended, "Answer.<end><tool_call>"));
    assert!(!accepts(&ended, "<<tool_call>"));
    assert!(!accepts(&ended, "<e<tool_call>"));
    // A required opener: no direct answer.
    let opened =
        JsonConstraint::with_reasoning_strict(without(), "</t><b>", "<t>", 4, true).unwrap();
    assert!(accepts(&opened, "<t>plan</t><b>Answer."));
    assert!(!accepts(&opened, "Answer."));
    assert!(!accepts(&opened, "<t>plan</t>name<tool_call>"));
    for (end, start, strict, open_required) in
        [("", "", 0, false), ("</t>", "", 4, false), ("</t>", "", 0, true)]
    {
        assert!(
            JsonConstraint::with_reasoning_strict(without(), end, start, strict, open_required)
                .is_err()
        );
    }

    // 256 bytes, a stop token, the marker as one special token and an empty
    // special token.
    let grammar = JsonConstraint::without_tools(ToolFormat::Qwen, "").unwrap();
    let vocabulary = Arc::new(
        ConstraintVocabulary::new(259, |i| {
            let text = match i {
                0..=255 => vec![i as u8],
                257 => b"<tool_call>".to_vec(),
                _ => Vec::new(),
            };
            Ok(Piece { text, stop: i == 256 })
        })
        .unwrap(),
    );
    let binding = TokenConstraint::new(grammar.clone(), vocabulary.clone());
    let mut state = grammar.start().unwrap();
    let mask = binding.allowed(&state).unwrap();
    assert!(mask[usize::from(b'a')] && mask[usize::from(b'<')] && mask[256] && mask[258]);
    assert!(!mask[257]);
    for byte in b"<tool_call" {
        state = vocabulary.accept(&grammar, &state, u32::from(*byte)).unwrap();
    }
    let mask = binding.allowed(&state).unwrap();
    assert!(!mask[usize::from(b'>')] && mask[usize::from(b's')] && mask[256]);
}

#[test]
fn forced_prefix_and_trie_tokenization() {
    let _serial = serial();
    let grammar = compile(
        r#"{
    "type": "object",
    "properties": {
      "act": {"type": "string", "enum": ["schedule", "decline"]},
      "urgent": {"type": "boolean"},
      "note": {"type": "string"}
    },
    "required": ["act", "urgent", "note"],
    "additionalProperties": false
  }"#,
        true,
    );
    let advance_all = |grammar: &JsonConstraint, text: &str| {
        let mut state = grammar.start().unwrap();
        for &byte in text.as_bytes() {
            state = grammar.advance(&state, byte).unwrap();
            assert!(!state.is_empty());
        }
        state
    };
    let forced = |state: &State, style: Option<&WhitespaceStyle>, previous: u8| {
        String::from_utf8(grammar.forced_prefix(state, 128, style, previous).unwrap()).unwrap()
    };

    // Strict mode (no whitespace bridging) stops at optional whitespace,
    // while still extracting forced literal key, enum and boolean spans.
    assert_eq!(forced(&advance_all(&grammar, "{\""), None, 0), "act\"");
    assert_eq!(forced(&advance_all(&grammar, "{\"act\":\"s"), None, 0), "chedule\"");
    assert_eq!(
        forced(&advance_all(&grammar, "{\"act\":\"schedule\",\"urgent\":t"), None, 0),
        "rue"
    );
    // Choice states return nothing.
    assert_eq!(forced(&advance_all(&grammar, "{\"act\":\""), None, 0), "");
    assert_eq!(forced(&advance_all(&grammar, "{\"act\":\"schedule\",\"urgent\":"), None, 0), "");
    // Complete states return nothing.
    let complete = advance_all(&grammar, "{\"act\":\"schedule\",\"urgent\":true,\"note\":\"ok\"}");
    assert_eq!(forced(&complete, None, 0), "");

    // A compact style bridges across ':' and ',' into the next keys.
    let compact = WhitespaceStyle {
        has_open: true,
        has_colon: true,
        has_comma: true,
        has_close: true,
        ..WhitespaceStyle::default()
    };
    assert_eq!(
        forced(&advance_all(&grammar, "{\"act\":\"s"), Some(&compact), b's'),
        "chedule\",\"urgent\":"
    );
    assert_eq!(
        forced(&advance_all(&grammar, "{\"act\":\"schedule\",\"urgent\":t"), Some(&compact), b't'),
        "rue,\"note\":\""
    );
    assert_eq!(
        forced(
            &advance_all(&grammar, "{\"act\":\"schedule\",\"urgent\":true,\"note\":\"ok\""),
            Some(&compact),
            b'"'
        ),
        "}"
    );

    // A pretty-printed style bridges with the observed indentation and
    // colon space.
    let pretty = WhitespaceStyle {
        after_open: "\n  ".into(),
        after_colon: " ".into(),
        after_comma: "\n  ".into(),
        before_close: "\n".into(),
        has_open: true,
        has_colon: true,
        has_comma: true,
        has_close: true,
    };
    assert_eq!(
        forced(&advance_all(&grammar, "{\n  \"act\": \"s"), Some(&pretty), b's'),
        "chedule\",\n  \"urgent\": "
    );
    assert_eq!(
        forced(
            &advance_all(
                &grammar,
                "{\n  \"act\": \"schedule\",\n  \"urgent\": true,\n  \"note\": \"ok\""
            ),
            Some(&pretty),
            b'"'
        ),
        "\n}"
    );

    // Nothing is forced until reasoning closes.
    let with_reasoning = JsonConstraint::with_reasoning(grammar.clone());
    assert!(
        with_reasoning
            .forced_prefix(&with_reasoning.start().unwrap(), 128, Some(&compact), 0)
            .unwrap()
            .is_empty()
    );

    // Native Qwen tool tags have strictly forced bytes (no optional JSON
    // whitespace).
    let arguments = JsonConstraint::tool_parameters(
        &parse(
            r#"{"type":"object","properties":{
    "city":{"type":"string"}},"required":["city"],"additionalProperties":false}"#,
        ),
        true,
        ToolFormat::Qwen,
    )
    .unwrap()
    .unwrap();
    let tools = JsonConstraint::with_tools(
        None,
        vec![("book_visit".into(), arguments)],
        true,
        false,
        ToolFormat::Qwen,
    )
    .unwrap()
    .unwrap();
    let tag = tools.forced_prefix(&advance_all(&tools, "<"), 128, None, 0).unwrap();
    assert!(tag.starts_with(b"tool_call>\n<function=book_visit>\n"), "{:?}", tag.escape_ascii());

    // The trie split takes the longest admitted tokens.
    let pieces: [&[u8]; 9] =
        [b"", b"c", b"chedule", b"\"", b",", b"\",\"", b"urgent", b":", b"\":"];
    let trie = vocabulary(&pieces, 0);
    let state = advance_all(&grammar, "{\"act\":\"s");
    let literal = grammar.forced_prefix(&state, 128, Some(&compact), b's').unwrap();
    assert_eq!(trie.tokenize_forced_prefix(&grammar, &state, &literal, 8).unwrap(), [2, 5, 6, 8]);
    // It stops at `max_tokens`.
    assert_eq!(trie.tokenize_forced_prefix(&grammar, &state, &literal, 2).unwrap(), [2, 5]);

    // Among equally long splits the lower token IDs win (`customer` +
    // `_record` over the late merge `customer_r` + `ecord`), and no token
    // crosses a JSON quote and letter boundary (`"customer`).
    let bpe_grammar = compile(
        r#"{"type":"object","properties":{
    "customer_record":{"type":"boolean"}},
    "required":["customer_record"],"additionalProperties":false}"#,
        true,
    );
    let bpe_pieces: [&[u8]; 8] =
        [b"", b"customer", b"_record", b"\":", b"\"", b"ecord", b"customer_r", b"\"customer"];
    let bpe_vocabulary = vocabulary(&bpe_pieces, 0);
    let bpe_state = advance_all(&bpe_grammar, "{");
    let bpe_compact =
        WhitespaceStyle { has_open: true, has_colon: true, ..WhitespaceStyle::default() };
    let bpe_literal = bpe_grammar.forced_prefix(&bpe_state, 128, Some(&bpe_compact), b'{').unwrap();
    assert_eq!(bpe_literal, b"\"customer_record\":");
    assert_eq!(
        bpe_vocabulary.tokenize_forced_prefix(&bpe_grammar, &bpe_state, &bpe_literal, 8).unwrap(),
        [4, 1, 2, 3]
    );
}
