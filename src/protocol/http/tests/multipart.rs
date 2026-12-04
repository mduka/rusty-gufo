//! Forms captured from curl, Python requests, Node.js and Go
//! (`fixtures/multipart`, as in Gufo 0.35.0's `multipart_test.cpp`): the
//! image API's limits read all five fields in order with the text as sent,
//! and the ASR and video limits, whose names must be unique, stop at the
//! second `image[]`:
//! cargo test --profile gpu-test -p gufo-http --test multipart

#![allow(clippy::unwrap_used)]

use gufo_http::multipart::{Failure, Limits, parse};

/// Names, whether each has a filename, and contents.
type Fields = Vec<(String, bool, Vec<u8>)>;

fn read(content_type: &[u8], body: &[u8], limits: Limits) -> Result<Fields, Failure> {
    let mut fields = Vec::new();
    parse(content_type, body, limits, &mut |field| {
        let name = String::from_utf8_lossy(field.name).into_owned();
        fields.push((name, field.has_filename, field.content.to_vec()));
        true
    })?;
    Ok(fields)
}

#[test]
fn client_forms() {
    let directory = format!("{}/tests/fixtures/multipart", env!("CARGO_MANIFEST_DIR"));
    let mut clients = 0;
    for entry in std::fs::read_dir(&directory).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "form") {
            continue;
        }
        let form = std::fs::read(&path).unwrap();
        let split = form
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap();
        let content_type = form[..split].strip_prefix(b"Content-Type: ").unwrap();
        let body = &form[split + 4..];
        let image = Limits {
            max_fields: 32,
            unique_names: false,
        };
        let fields = read(content_type, body, image).unwrap();
        let names: Vec<&str> = fields.iter().map(|(name, _, _)| name.as_str()).collect();
        assert_eq!(
            names,
            ["model", "prompt", "file", "image[]", "image[]"],
            "{path:?}"
        );
        assert_eq!(
            fields.iter().map(|field| field.1).collect::<Vec<_>>(),
            [false, false, true, true, true],
            "{path:?}"
        );
        assert_eq!(fields[0].2, b"whisper-1", "{path:?}");
        assert_eq!(fields[1].2, "Grüße \"quoted\"".as_bytes(), "{path:?}");
        assert!(fields[2].2.starts_with(b"RIFF\0\x01"), "{path:?}");
        assert!(fields[3].2.starts_with(b"\x89PNG\r\n"), "{path:?}");
        assert!(fields[4].2.ends_with(b"~\x7f"), "{path:?}");
        for max_fields in [12, 16] {
            let unique = Limits {
                max_fields,
                unique_names: true,
            };
            assert_eq!(
                read(content_type, body, unique),
                Err(Failure::Duplicate(b"image[]".to_vec())),
                "{path:?}"
            );
        }
        clients += 1;
    }
    assert_eq!(clients, 4);
}
