//! The `GUFOMNF2` disk manifest of the component cache and its CRC-64:
//! Gufo 0.36.0's `src/core/cache_manifest`, without its C ABI.
//! `manifest.rs` is taken verbatim; `crc.rs` too, but for its folding path,
//! which this build compiles in by target feature (PCLMULQDQ and SSSE3)
//! instead of detecting the CPU, so that it needs no `unsafe`. The checksum
//! is the same either way. Files, directories, recovery, durability and
//! retention stay with the caller.
//!
//! [`encode`] validates a manifest and writes it into the buffer of the
//! encoded length the caller hands out; [`plan`] reads the counts of an
//! encoded manifest, so the caller can charge its storage before
//! [`decode`] validates it and reports it to a [`Sink`].

#![forbid(unsafe_code)]

pub mod crc;
mod manifest;

pub use manifest::{
    APPEND_ROWS, Component, FORMAT_VERSION, Failure, Header, MAGIC, MAX_COMPONENTS,
    MAX_INPUT_BYTES, MAX_MANIFEST_BYTES, MAX_PURPOSE, MAX_REFERENCES, MAX_TOKENS, PRIVATE_STATE,
    Payload, Plan, Sink, Stopped, WINDOW_FORMAT_VERSION, WINDOW_ROWS, decode, encode, plan,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Seen {
        header: Header,
        tokens: Vec<u32>,
        components: Vec<Component<usize>>,
        chunks: Vec<Payload>,
        input: Vec<u8>,
        stop: bool,
    }

    impl Sink for Seen {
        fn begin(
            &mut self,
            header: &Header,
            input: &[u8],
            _: usize,
            _: usize,
        ) -> Result<(), Stopped> {
            self.header = *header;
            self.input = input.to_vec();
            if self.stop {
                return Err(Stopped);
            }
            Ok(())
        }

        fn tokens(&mut self, tokens: &[u32]) -> Result<(), Stopped> {
            self.tokens.extend_from_slice(tokens);
            Ok(())
        }

        fn component(&mut self, component: &Component<usize>) -> Result<(), Stopped> {
            self.components.push(*component);
            Ok(())
        }

        fn chunks(&mut self, chunks: &[Payload]) -> Result<(), Stopped> {
            self.chunks.extend_from_slice(chunks);
            Ok(())
        }
    }

    fn payload(n: u8, bytes: u64) -> Payload {
        Payload {
            file: [n; 16],
            bytes,
            checksum: u64::from(n),
        }
    }

    #[test]
    fn manifests_round_trip() {
        let chunk_list = [payload(1, 64), payload(2, 64)];
        let token_list: Vec<u32> = (0..40).collect();
        let components = [
            Component {
                id: 1,
                layout_version: 1,
                kind: APPEND_ROWS,
                row_bytes: 4,
                rows_per_chunk: 16,
                state_bytes: 0,
                window_rows: 0,
                position_id: 1,
                valid_rows: 40,
                chunks: &chunk_list[..],
                tail: Some(payload(3, 32)),
                private_state: None,
            },
            Component {
                id: 2,
                layout_version: 1,
                kind: PRIVATE_STATE,
                row_bytes: 0,
                rows_per_chunk: 0,
                state_bytes: 8,
                window_rows: 0,
                position_id: 2,
                valid_rows: 40,
                chunks: &[][..],
                tail: None,
                private_state: Some(payload(4, 8)),
            },
        ];
        let header = Header {
            checkpoint: 5,
            lineage: 6,
            compatibility: [7; 32],
            purpose: 1,
            rank: 2,
        };
        let input = b"identity";
        let mut out = Vec::new();
        encode(&header, input, &token_list, &components, |len| {
            out.resize(len, 0);
            Ok(&mut out[..])
        })
        .unwrap();
        assert_eq!(&out[..8], &MAGIC);
        assert_eq!(
            plan(&out).unwrap(),
            Plan {
                input_bytes: 8,
                tokens: 40,
                components: 2,
                chunks: 2,
                references: 4,
            }
        );
        let mut seen = Seen::default();
        decode(&out, &mut seen).unwrap();
        assert_eq!(seen.header, header);
        assert_eq!(seen.input, input);
        assert_eq!(seen.tokens, token_list);
        assert_eq!(seen.chunks, chunk_list);
        assert_eq!(seen.components.len(), 2);
        assert_eq!(seen.components[0].chunks, 2);
        assert_eq!(seen.components[0].tail, Some(payload(3, 32)));
        assert_eq!(seen.components[1].private_state, Some(payload(4, 8)));

        let mut stopped = Seen {
            stop: true,
            ..Seen::default()
        };
        assert_eq!(decode(&out, &mut stopped), Err(Failure::Stopped));
        assert_eq!(
            encode(&header, input, &token_list, &components, |_| Err(Stopped)),
            Err(Failure::Stopped)
        );
        assert_eq!(
            decode(&out[..out.len() - 1], &mut Seen::default()),
            Err(Failure::Rejected)
        );
    }

    #[test]
    fn checksum() {
        // The catalogue check value of CRC-64/ECMA-182.
        assert_eq!(crc::checksum(b"123456789", 0), 0x6c40_df5f_0b49_7347);
        assert_eq!(crc::checksum(&[], 3), 3);
    }
}
