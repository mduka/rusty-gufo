//! Provider-described call syntaxes (upstream's `TestProviderToolSyntax`,
//! `TestProviderReasoningMarkup`, `TestProviderTaggedSyntax`, Gufo #1303's
//! `TestProviderCallListAndKeywordSyntax`, Gufo #2141's
//! `TestToolSyntaxWithoutClose` and Gufo #2176's `TestAnyOrderRootArguments`
//! in `tests/core/json_constraint_test.cpp`).

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_core::json::{Value, parse_str};
use gufo_core::json_constraint::{
    JsonConstraint, TaggedArguments, Tool, ToolFormat, ToolSyntax, ValueSyntax,
};

/// The grammar caches are process-wide and bounded; identity checks must
/// not race another test's compilations.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn parse(text: &str) -> Value {
    parse_str(text).unwrap()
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

fn parameters(schema: &Value, strict: bool, syntax: &ToolSyntax) -> Arc<JsonConstraint> {
    JsonConstraint::tool_parameters_syntax(schema, strict, syntax).unwrap()
}

fn with_tools(
    answer: Option<Arc<JsonConstraint>>,
    tools: &[Tool],
    required: bool,
    parallel: bool,
    syntax: &ToolSyntax,
) -> Arc<JsonConstraint> {
    JsonConstraint::with_tools_syntax(answer, tools.to_vec(), required, parallel, syntax)
        .unwrap()
        .unwrap()
}

/// An invented native syntax, absent from `ToolFormat`, with non-JSON value
/// framing: `<<invoke:NAME>>{key:«text»,n:1}<</invoke>>`, guillemet
/// strings, bare keys, no whitespace and sorted members.
fn ledger_syntax() -> ToolSyntax {
    ToolSyntax {
        open: "<<invoke:".into(),
        name_suffix: ">>".into(),
        close: "<</invoke>>".into(),
        name_delimiters: ">".into(),
        values: ValueSyntax {
            string_open: "«".into(),
            string_close: "»".into(),
            bare_keys: true,
            whitespace: false,
            sorted_keys: true,
            any_order_root: false,
            keyword_root: false,
        },
        reasoning_header: true,
        ..ToolSyntax::default()
    }
}

/// `any_order_root`: a closed root object's members in any order, each
/// once, with its required members; nested objects keep schema order.
/// Narrow (subset rules) and wide (argument sets, more than 10 members)
/// objects (Gufo #2176's `TestAnyOrderRootArguments`).
#[test]
fn any_order_root_arguments() {
    let _serial = serial();
    let mut syntax = ToolSyntax {
        open: "[TOOL_CALLS]".into(),
        name_suffix: "[ARGS]".into(),
        name_delimiters: "<".into(),
        ..ToolSyntax::default()
    };
    syntax.values.any_order_root = true;
    let narrow = parse(
        r#"{"type":"object","properties":{
        "action":{"type":"string","enum":["update"]},
        "status":{"type":"string","enum":["pending","completed"]},
        "id":{"type":"integer"},
        "meta":{"type":"object","properties":{"a":{"type":"integer"},
          "b":{"type":"integer"}},"additionalProperties":false}},
        "required":["action","id"],"additionalProperties":false}"#,
    );
    let p = parameters(&narrow, false, &syntax);
    assert!(accepts(&p, r#"{"action": "update", "id": 1}"#));
    assert!(accepts(&p, r#"{"id": 1, "action": "update"}"#));
    assert!(accepts(&p, r#"{"action": "update", "id": 1, "status": "completed"}"#));
    assert!(accepts(&p, r#"{"status": "pending", "id": 2, "action": "update"}"#));
    assert!(accepts(&p, r#"{"meta": {"a": 1, "b": 2}, "id": 1, "action": "update"}"#));
    assert!(!accepts(&p, r#"{"meta": {"b": 2, "a": 1}, "id": 1, "action": "update"}"#));
    assert!(!accepts(&p, r#"{"action": "update"}"#));
    assert!(!accepts(&p, r#"{"action": "update", "id": 1, "id": 2}"#));
    assert!(!accepts(&p, r#"{"action": "update", "id": 1,}"#));
    assert!(!accepts(&p, r#"{, "action": "update", "id": 1}"#));
    assert!(!accepts(&p, r#"{"action": "update", "id": 1, "x": 0}"#));
    // 12 members (as #641's todo tool): argument sets.
    let names = [
        "action",
        "subject",
        "description",
        "activeForm",
        "status",
        "blockedBy",
        "addBlockedBy",
        "removeBlockedBy",
        "owner",
        "metadata",
        "id",
        "includeDeleted",
    ];
    let properties: Vec<String> =
        names.iter().map(|name| format!(r#""{name}":{{"type":"integer"}}"#)).collect();
    let wide = parse(&format!(
        r#"{{"type":"object","properties":{{{}}},
        "required":["action"],"additionalProperties":false}}"#,
        properties.join(",")
    ));
    let w = parameters(&wide, false, &syntax);
    assert!(accepts(&w, r#"{"action": 1, "id": 1, "status": 2}"#));
    assert!(accepts(&w, r#"{"status": 2, "action": 1}"#));
    assert!(accepts(&w, r#"{"includeDeleted": 0, "subject": 3, "action": 1}"#));
    assert!(!accepts(&w, r#"{"id": 1, "status": 2}"#));
    assert!(!accepts(&w, r#"{"action": 1, "id": 1, "id": 1}"#));
    assert!(!accepts(&w, r#"{}"#));
    // Without the flag, optional members in schema order, as before: id
    // (declared after status) cannot precede it.
    let mut ordered = syntax.clone();
    ordered.values.any_order_root = false;
    let o = parameters(&wide, false, &ordered);
    assert!(accepts(&o, r#"{"action": 1, "status": 2, "id": 1}"#));
    assert!(!accepts(&o, r#"{"action": 1, "id": 1, "status": 2}"#));
}

#[test]
fn provider_tool_syntax() {
    let _serial = serial();
    let syntax = ledger_syntax();
    let schema = parse(
        r#"{"type":"object","properties":{
        "units":{"type":"string","enum":["metric","imperial"]},
        "city":{"type":"string","minLength":1},
        "days":{"type":"integer","minimum":1,"maximum":7},
        "a:b":{"type":"boolean"},
        "options":{"type":"object","properties":{"zone":{"type":"string"},
          "alerts":{"type":"array","items":{"type":"integer"}}},
          "required":["zone"],"additionalProperties":false}},
        "required":["city","days"],"additionalProperties":false}"#,
    );
    let grammar = parameters(&schema, false, &syntax);
    assert!(Arc::ptr_eq(&grammar, &parameters(&schema, false, &syntax)));
    // Sorted members, bare keys, guillemet strings and compact JSON scalars.
    assert!(accepts(&grammar, "{city:«Paris»,days:3}"));
    assert!(accepts(
        &grammar,
        "{«a:b»:true,city:«Paris»,days:3,options:{alerts:[1,2],zone:«CET»},units:«metric»}"
    ));
    // Undelimited keys need quoting, string text may contain JSON quotes and
    // other dialects' markers, and the predicates still apply.
    assert!(accepts(&grammar, "{city:«\"<tool_call>\"»,days:7}"));
    for rejected in [
        "{city:«»,days:3}",
        "{city:«Paris»,days:8}",
        "{city:«Paris»,days:«3»}",
        "{city:«Paris»,days:3,units:«kelvin»}",
        "{days:3}",
        "{city:«Paris»,days:}",
        "{city:«Pa»ris»,days:3}",
        "{days:3,city:«Paris»}",
        "{city:«Paris»,days:3,extra:1}",
        "{a:b:true,city:«Paris»,days:3}",
        "{city: «Paris»,days:3}",
        r#"{"city":"Paris","days":3}"#,
        "{city:«Paris»,days:3,options:{}}",
    ] {
        assert!(!accepts(&grammar, rejected), "{rejected}");
    }

    // Strict schemas keep their contract; unsupported ones are errors.
    let strict = parse(
        r#"{"type":"object","properties":{
        "path":{"type":"string"},"lines":{"type":["integer","null"]}},
        "required":["path","lines"],"additionalProperties":false}"#,
    );
    let exact = parameters(&strict, true, &syntax);
    assert!(accepts(&exact, "{lines:null,path:«/tmp/a»}"));
    assert!(accepts(&exact, "{lines:4,path:«/tmp/a»}"));
    assert!(!accepts(&exact, "{path:«/tmp/a»}"));
    let unsupported = parse(
        r#"{"type":"object","properties":{"x":{"not":{}}},
        "required":["x"],"additionalProperties":false}"#,
    );
    assert!(JsonConstraint::tool_parameters_syntax(&unsupported, true, &syntax).is_err());
    // A string the delimiters cannot carry is no exact grammar either.
    let delimited = parse(
        r#"{"type":"object","properties":{"x":{"const":"a»b"}},
        "required":["x"],"additionalProperties":false}"#,
    );
    assert!(JsonConstraint::tool_parameters_syntax(&delimited, true, &syntax).is_err());

    // An open schema keeps the envelope with any object in the value syntax.
    let open =
        parameters(&parse(r#"{"type":"object","additionalProperties":true}"#), false, &syntax);
    assert!(Arc::ptr_eq(&open, &JsonConstraint::open_tool_parameters_syntax(&syntax).unwrap()));
    assert!(accepts(&open, "{}"));
    assert!(accepts(&open, "{x:1,y:«s»,z:[true,null,{w:«v»}]}"));
    assert!(!accepts(&open, r#"{x:"s"}"#));
    assert!(!accepts(&open, "{x:1 }"));
    assert!(!accepts(&open, "{«x:1}"));
    // An empty schema declares no arguments, as on the built-in routes.
    let none = parameters(&parse("{}"), false, &syntax);
    assert!(accepts(&none, "{}"));
    assert!(!accepts(&none, "{x:1}"));
    // Where the JSON route falls back to any object, so does the native one.
    let guided =
        parameters(&parse(r#"{"type":"object","properties":{"x":{"not":{}}}}"#), false, &syntax);
    assert!(Arc::ptr_eq(&guided, &open));

    let call = "<<invoke:weather>>{city:«Paris»,days:3}<</invoke>>";
    let other = "<<invoke:clock>>{}<</invoke>>";
    let empty = parameters(
        &parse(r#"{"type":"object","properties":{},"additionalProperties":false}"#),
        false,
        &syntax,
    );
    let tools: Vec<Tool> = vec![("weather".into(), grammar), ("clock".into(), empty.clone())];
    // tool_choice=required: only whitespace may precede the native marker.
    let required = with_tools(None, &tools, true, false, &syntax);
    assert!(Arc::ptr_eq(&required, &with_tools(None, &tools, true, false, &syntax)));
    assert!(accepts(&required, call));
    assert!(accepts(&required, format!("\n{other}")));
    assert!(!accepts(&required, format!("I will call it. {call}")));
    assert!(!accepts(&required, "plain answer"));
    assert!(!accepts(&required, format!("{call}{other}")));
    assert!(!accepts(&required, "<<invoke:unknown>>{city:«Paris»,days:3}<</invoke>>"));
    assert!(!accepts(&required, "<<invoke:weather>>{city:«Paris»}<</invoke>>"));
    assert!(!accepts(&required, r#"<tool_call>{"name":"weather","arguments":{}}</tool_call>"#));
    let parallel = with_tools(None, &tools, true, true, &syntax);
    assert!(accepts(&parallel, format!("{call}{other}")));
    assert!(accepts(&parallel, format!("{call}\n{other}")));
    // tool_choice=auto: prose, including another dialect's markers, is text.
    let automatic = with_tools(None, &tools, false, true, &syntax);
    assert!(accepts(&automatic, "plain answer"));
    assert!(accepts(&automatic, r#"<tool_call>{"name":"weather"}</tool_call> <|tool_call>"#));
    assert!(accepts(&automatic, format!("Checking. {call} Then {other}")));
    assert!(!accepts(&automatic, "Checking. <<invoke:weather>>{days:3}"));
    // A response format closes the output after the calls.
    let formatted =
        with_tools(Some(JsonConstraint::object().unwrap()), &tools, false, false, &syntax);
    assert!(accepts(&formatted, r#"{"final":true}"#));
    assert!(accepts(&formatted, call));
    assert!(!accepts(&formatted, format!("{call} trailing")));
    // The reasoning phase ends at the native call header.
    let thinking = JsonConstraint::with_reasoning(required);
    assert!(accepts(&thinking, format!("Need the weather.{call}")));
    assert!(accepts(&thinking, format!("Need the weather.</think>{call}")));
    assert!(accepts(&thinking, format!("Quoted `<<invoke:` stays thought.</think>{call}")));
    assert!(!accepts(&thinking, "Need the weather.</think>no call"));
    // Tool names the parser could not delimit cannot be constrained.
    assert!(
        JsonConstraint::with_tools_syntax(None, vec![("a>b".into(), empty)], true, false, &syntax)
            .is_err()
    );
}

/// Reasoning framed by provider delimiters: a multi-token opener with a
/// newline, a close whose prefix overlaps itself, and both the prompt-opened
/// phase and the phase the model opens itself.
#[test]
fn provider_reasoning_markup() {
    let _serial = serial();
    let (open, close) = ("[[ponder>>\n", "<<ponder]]");
    // The default markup is the classic grammar, for every answer shape.
    let object = JsonConstraint::object().unwrap();
    let qwen_tools = JsonConstraint::with_tools(
        None,
        vec![("a".into(), JsonConstraint::open_tool_parameters(ToolFormat::Qwen).unwrap())],
        false,
        true,
        ToolFormat::Qwen,
    )
    .unwrap()
    .unwrap();
    let dsml_tools = JsonConstraint::with_tools(
        Some(object.clone()),
        vec![("a".into(), JsonConstraint::open_tool_parameters(ToolFormat::DeepSeek).unwrap())],
        true,
        false,
        ToolFormat::DeepSeek,
    )
    .unwrap()
    .unwrap();
    for answer in [object.clone(), qwen_tools, dsml_tools] {
        let classic = JsonConstraint::with_reasoning(answer.clone());
        assert!(Arc::ptr_eq(
            &classic,
            &JsonConstraint::with_reasoning_markup(answer.clone(), "</think>", "").unwrap()
        ));
        assert!(!Arc::ptr_eq(
            &classic,
            &JsonConstraint::with_reasoning_markup(answer, close, "").unwrap()
        ));
    }
    assert!(JsonConstraint::with_reasoning_markup(object.clone(), "", "").is_err());

    let syntax = ledger_syntax();
    let schema = parse(
        r#"{"type":"object","properties":{"city":{"type":"string"}},
        "required":["city"],"additionalProperties":false}"#,
    );
    let tools: Vec<Tool> = vec![("weather".into(), parameters(&schema, true, &syntax))];
    let call = "<<invoke:weather>>{city:«Paris»}<</invoke>>";
    let required = with_tools(None, &tools, true, false, &syntax);
    // Prompt-opened reasoning, then a call.
    let opened = JsonConstraint::with_reasoning_markup(required.clone(), close, "").unwrap();
    assert!(accepts(&opened, format!("Need the weather.<<ponder]]{call}")));
    assert!(accepts(&opened, format!("Need the weather.<<ponder]]\n{call}")));
    assert!(accepts(&opened, format!("Need the weather.{call}")));
    assert!(accepts(&opened, format!("Overlap <<<ponder]]{call}")));
    assert!(accepts(&opened, format!("Quoted `<<invoke:` stays.<<ponder]]{call}")));
    assert!(!accepts(&opened, "Need the weather.<<ponder]]no call"));
    assert!(!accepts(&opened, "Need the weather.</think>no call"));
    // Reasoning the model opens itself.
    let automatic = JsonConstraint::with_reasoning_markup(required, close, open).unwrap();
    assert!(accepts(&automatic, format!("[[ponder>>\nNeed the weather.<<ponder]]{call}")));
    assert!(accepts(&automatic, format!("[[ponder>>\nNeed the weather.{call}")));
    assert!(accepts(&automatic, call));
    assert!(!accepts(&automatic, format!("<think>\nNeed the weather.</think>{call}")));
    assert!(!accepts(&automatic, format!("[[ponder>>Need the weather.<<ponder]]{call}")));
    assert!(!accepts(&automatic, format!("Need the weather.<<ponder]]{call}")));
    // Automatic tool choice keeps reasoning-only and plain answers.
    let optional = JsonConstraint::with_reasoning_markup(
        with_tools(None, &tools, false, false, &syntax),
        close,
        open,
    )
    .unwrap();
    assert!(accepts(&optional, "[[ponder>>\nThinking only"));
    assert!(accepts(&optional, "[[ponder>>\nPlan.<<ponder]]Plain answer."));
    assert!(accepts(&optional, "Plain answer."));
    // A response format without tools: the provider's close alone ends the
    // phase, including after an overlapping prefix.
    let formatted = JsonConstraint::with_reasoning_markup(object.clone(), close, "").unwrap();
    assert!(accepts(&formatted, "Plan.<<ponder]]{\"x\":1}"));
    assert!(accepts(&formatted, "Plan <<<ponder]]{\"x\":1}"));
    assert!(accepts(&formatted, "Plan.</think> is text.<<ponder]]{}"));
    assert!(!accepts(&formatted, "Plan.</think>{\"x\":1}"));
    let framed = JsonConstraint::with_reasoning_markup(object, close, open).unwrap();
    assert!(accepts(&framed, "[[ponder>>\nPlan.<<ponder]]{}"));
    assert!(accepts(&framed, "{}"));
    assert!(!accepts(&framed, "<think>\nPlan.</think>{}"));
    assert!(!accepts(&framed, "[[ponder>>\nPlan.</think>{}"));
}

/// DSML tag text in the V4.1 spelling: a space after ｜DSML｜ and the call
/// block named `calls`.
fn dsml_variant(text: &str) -> String {
    text.replace("｜DSML｜tool_calls", "｜DSML｜ calls")
        .replace("｜DSML｜invoke", "｜DSML｜ invoke")
        .replace("｜DSML｜parameter", "｜DSML｜ parameter")
}

/// A tagged dialect variant needs only provider data: the built-in DeepSeek
/// descriptor with other tag text accepts exactly the translated outputs.
#[test]
fn provider_tagged_syntax() {
    let _serial = serial();
    let mut variant = ToolFormat::DeepSeek.syntax().unwrap().clone();
    variant.open = dsml_variant(&variant.open);
    variant.name_prefix = dsml_variant(&variant.name_prefix);
    variant.close = dsml_variant(&variant.close);
    variant.block_close = dsml_variant(&variant.block_close);
    let tags = variant.tagged.as_mut().unwrap();
    tags.parameter_open = dsml_variant(&tags.parameter_open);
    tags.value_close = dsml_variant(&tags.value_close);
    assert_eq!(variant.open, "<｜DSML｜ calls>");
    assert_eq!(variant.tagged.as_ref().unwrap().parameter_open, "<｜DSML｜ parameter name=\"");
    assert!(ToolFormat::Json.syntax().is_none());
    let fixture = parse(include_str!("fixtures/llama_cpp_tool_grammar.json"));
    let mut rows = 0;
    for row in fixture.find("rows").unwrap().items() {
        if row.member_str("format", "") != "deepseek" {
            continue;
        }
        let parameters_schema = row.find("parameters").unwrap();
        for parallel in [false, true] {
            let v4 = JsonConstraint::with_tools(
                None,
                vec![(
                    "record".into(),
                    JsonConstraint::tool_parameters(parameters_schema, false, ToolFormat::DeepSeek)
                        .unwrap()
                        .unwrap(),
                )],
                true,
                parallel,
                ToolFormat::DeepSeek,
            )
            .unwrap()
            .unwrap();
            let v41 = with_tools(
                None,
                &[("record".into(), parameters(parameters_schema, false, &variant))],
                true,
                parallel,
                &variant,
            );
            let output = row.member_str("output", "");
            assert_eq!(accepts(&v4, &output), accepts(&v41, dsml_variant(&output)));
            assert!(!accepts(&v41, &output) || dsml_variant(&output) == output);
        }
        rows += 1;
    }
    assert!(rows > 300);
    // Untyped key/value tags in another layout, where only the schema types
    // values: strings raw, other values JSON.
    let pairs = ToolSyntax {
        open: "<tool_call>".into(),
        name_suffix: "\n".into(),
        close: "</tool_call>".into(),
        name_delimiters: "\n<".into(),
        tagged: Some(TaggedArguments {
            parameter_open: "<arg_key>".into(),
            raw_value_open: "</arg_key>\n<arg_value>".into(),
            typed_value_open: "</arg_key>\n<arg_value>".into(),
            value_close: "</arg_value>".into(),
            parameter_separator: "\n".into(),
        }),
        ..ToolSyntax::default()
    };
    let weather = parse(
        r#"{"type":"object","properties":{
        "city":{"type":"string"},"days":{"type":"integer"}},
        "required":["city"],"additionalProperties":false}"#,
    );
    let paired = with_tools(
        None,
        &[("get".into(), parameters(&weather, false, &pairs))],
        true,
        true,
        &pairs,
    );
    let city = "<arg_key>city</arg_key>\n<arg_value>Paris 75</arg_value>\n";
    assert!(accepts(&paired, format!("<tool_call>get\n{city}</tool_call>")));
    assert!(accepts(
        &paired,
        format!(
            "<tool_call>get\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n{city}\
             </tool_call>\n<tool_call>get\n{city}</tool_call>"
        )
    ));
    assert!(!accepts(
        &paired,
        format!(
            "<tool_call>get\n<arg_key>days</arg_key>\n<arg_value>x</arg_value>\n{city}</tool_call>"
        )
    ));
    assert!(!accepts(&paired, "<tool_call>get\n</tool_call>"));
    assert!(!accepts(&paired, format!("<tool_call>get\n{city}</tool_call> more")));
    // The built-in formats are these descriptors.
    let schema = parse(
        r#"{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}"#,
    );
    for format in [ToolFormat::Qwen, ToolFormat::DeepSeek, ToolFormat::Gemma4] {
        assert!(Arc::ptr_eq(
            &JsonConstraint::tool_parameters(&schema, false, format).unwrap().unwrap(),
            &parameters(&schema, false, format.syntax().unwrap())
        ));
    }
}

/// Call lists with keyword arguments, and calls that repeat their name
/// (Gufo #1303).
#[test]
fn provider_call_list_and_keyword_syntax() {
    let _serial = serial();
    let python = ToolSyntax {
        open: "<|call|>[".into(),
        name_suffix: "(".into(),
        close: ")".into(),
        call_separator: ", ".into(),
        block_close: "]<|end|>".into(),
        name_delimiters: "( ".into(),
        values: ValueSyntax {
            string_open: "'".into(),
            string_close: "'".into(),
            keyword_root: true,
            ..ValueSyntax::default()
        },
        ..ToolSyntax::default()
    };
    let schema = parse(
        r#"{"type":"object","properties":{
        "city":{"type":"string"},"units":{"type":"string","enum":["c","f"]},
        "days":{"type":"integer"},"on":{"type":"boolean"},"nothing":{"type":"null"},
        "tags":{"type":"array","items":{"type":"string"}}},
        "required":["city"],"additionalProperties":false}"#,
    );
    let empty = parse(r#"{"type":"object","properties":{},"additionalProperties":false}"#);
    let build = |parallel: bool| {
        let tools: Vec<Tool> = vec![
            ("weather".into(), parameters(&schema, false, &python)),
            ("clock".into(), parameters(&empty, false, &python)),
        ];
        with_tools(None, &tools, true, parallel, &python)
    };
    let many = build(true);
    let one = build(false);
    assert!(accepts(&many, "<|call|>[weather(city='Paris')]<|end|>"));
    assert!(accepts(
        &many,
        "<|call|>[weather(city=\"Paris\", days=3, on=True, nothing=None, tags=[\"a\", \"b\"])]<|end|>"
    ));
    assert!(accepts(&many, "<|call|>[weather(city='Paris', units='c')]<|end|>"));
    assert!(accepts(&many, "<|call|>[weather(city='Paris', on=false, nothing=null)]<|end|>"));
    assert!(accepts(&many, "<|call|>[clock(), weather(city='A'), clock()]<|end|>"));
    assert!(accepts(&one, "<|call|>[clock()]<|end|>"));
    assert!(!accepts(&one, "<|call|>[clock(), clock()]<|end|>"));
    for rejected in [
        "<|call|>[weather(city='Paris')",
        "<|call|>[weather(city='Paris') clock()]<|end|>",
        "<|call|>[weather()]<|end|>",
        "<|call|>[weather(city='Paris', units='k')]<|end|>",
        "<|call|>[weather(city=1)]<|end|>",
        "<|call|>[weather(city='Paris', days=True)]<|end|>",
        "<|call|>[weather(city='Paris', tags=['a'])]<|end|>",
        "<|call|>[weather(city='Paris', city='X')]<|end|>",
        "<|call|>[weather(city='Paris')]<|end|>x",
    ] {
        assert!(!accepts(&many, rejected), "{rejected}");
    }
    // A property that is no identifier cannot be a keyword argument.
    let dashed = parse(
        r#"{"type":"object","properties":{"a-b":{"type":"string"}},
        "required":["a-b"],"additionalProperties":false}"#,
    );
    assert!(JsonConstraint::tool_parameters_syntax(&dashed, true, &python).is_err());
    // Without a schema, any keyword arguments.
    let any = with_tools(
        None,
        &[("f".into(), JsonConstraint::open_tool_parameters_syntax(&python).unwrap())],
        true,
        false,
        &python,
    );
    assert!(accepts(&any, "<|call|>[f()]<|end|>"));
    assert!(accepts(&any, "<|call|>[f(x=1, y='z', z={\"k\": [1]}, w=None)]<|end|>"));
    assert!(!accepts(&any, "<|call|>[f(1)]<|end|>"));
    assert!(!accepts(&any, "<|call|>[f(x 1)]<|end|>"));

    // The function's name twice and one message per call.
    let channels = ToolSyntax {
        open: " to=".into(),
        name_suffix: "<|msg|>".into(),
        repeat_prefix: "<call name=\"".into(),
        repeat_suffix: "\">".into(),
        close: "</call>".into(),
        call_separator: "<|next|>".into(),
        name_delimiters: "<\" ".into(),
        tagged: Some(TaggedArguments {
            parameter_open: "<p ".into(),
            raw_value_open: ">".into(),
            typed_value_open: ">".into(),
            value_close: "</p>".into(),
            parameter_separator: String::new(),
        }),
        ..ToolSyntax::default()
    };
    let schema = parse(
        r#"{"type":"object","properties":{"a":{"type":"string"}},
        "required":["a"],"additionalProperties":false}"#,
    );
    let calls = with_tools(
        None,
        &[
            ("f".into(), parameters(&schema, false, &channels)),
            ("g".into(), parameters(&schema, false, &channels)),
        ],
        true,
        true,
        &channels,
    );
    assert!(accepts(&calls, " to=f<|msg|><call name=\"f\"><p a>x</p></call>"));
    assert!(accepts(
        &calls,
        " to=f<|msg|><call name=\"f\"><p a>x</p></call><|next|> to=g<|msg|><call name=\"g\"><p a>y</p></call>"
    ));
    assert!(!accepts(&calls, " to=f<|msg|><call name=\"g\"><p a>x</p></call>"));
    assert!(!accepts(
        &calls,
        " to=f<|msg|><call name=\"f\"><p a>x</p></call> to=g<|msg|><call name=\"g\"><p a>y</p></call>"
    ));
    assert!(!accepts(&calls, " to=h<|msg|><call name=\"h\"><p a>x</p></call>"));
}

/// Mistral's calls have no close literal: `[TOOL_CALLS]NAME[ARGS]{...}` ends
/// with its JSON object. A syntax may omit `close` only when JSON arguments
/// follow a name suffix; tagged and keyword arguments have no such end
/// (Gufo #2141's `TestToolSyntaxWithoutClose`).
#[test]
fn tool_syntax_without_close() {
    let _serial = serial();
    let syntax = ToolSyntax {
        open: "<[TOOL_CALLS]>".into(),
        name_suffix: "<[ARGS]>".into(),
        name_delimiters: "<".into(),
        ..ToolSyntax::default()
    };
    let schema = parse(
        r#"{"type":"object","properties":{
        "part":{"type":"string"}},"required":["part"],"additionalProperties":false}"#,
    );
    let tools: Vec<Tool> = vec![("lookup_bin".into(), parameters(&schema, false, &syntax))];
    let call = r#"<[TOOL_CALLS]>lookup_bin<[ARGS]>{"part": "XK-71"}"#;
    let required = with_tools(None, &tools, true, false, &syntax);
    assert!(accepts(&required, call));
    assert!(!accepts(&required, r#"<[TOOL_CALLS]>lookup_bin<[ARGS]>{"part": "XK-71""#));
    assert!(!accepts(&required, r#"<[TOOL_CALLS]>lookup_bin<[ARGS]>{}"#));
    assert!(!accepts(&required, r#"<[TOOL_CALLS]>find_bin<[ARGS]>{"part": "XK-71"}"#));
    let parallel = with_tools(None, &tools, true, true, &syntax);
    assert!(accepts(&parallel, format!("{call}{call}")));
    let automatic = with_tools(None, &tools, false, false, &syntax);
    assert!(accepts(&automatic, "The bin is A3."));
    assert!(accepts(&automatic, call));
    // Without a name suffix, or with keyword arguments, nothing ends the call.
    let refused = |broken: &ToolSyntax| {
        JsonConstraint::with_tools_syntax(None, tools.clone(), true, false, broken).is_err()
    };
    let mut unnamed = syntax.clone();
    unnamed.name_suffix.clear();
    assert!(refused(&unnamed));
    let mut keywords = syntax.clone();
    keywords.values.keyword_root = true;
    assert!(refused(&keywords));
}
