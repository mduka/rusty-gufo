# Audio decoder fixtures

`vorbis-first.ogg` and `vorbis-second.ogg` are Gufo 0.34.0's
`tests/fixtures/audio` files: generated mono Vorbis tones that exercise
chained Ogg decoding in `tests/decode.rs`. The first stream has three audio
pages, so damaging the middle audio page leaves the final page's declared
length available for the truncation check. The second stream uses a
different tone and duration. Gufo generated them with FFmpeg 8.1.2 and
libvorbis:

```sh
ffmpeg -v error -f lavfi \
  -i 'sine=frequency=440:sample_rate=48000:duration=2.2' \
  -c:a libvorbis -fflags +bitexact -y vorbis-first.ogg
ffmpeg -v error -f lavfi \
  -i 'sine=frequency=880:sample_rate=48000:duration=0.2' \
  -c:a libvorbis -fflags +bitexact -y vorbis-second.ogg
```

The test concatenates the streams in memory and checks that only the first
stream is returned, matching libsndfile.

`opus.webm` is the `kWebm` input of Gufo 0.39.0's
`tests/formats/audio_decode/audio_decode_test.cpp`: 20 ms of a 440 Hz sine
in Ogg Opus remuxed to WebM as a live stream, as browsers' MediaRecorder
writes it (`ffmpeg -i opus.ogg -c copy -map_metadata -1 -fflags +bitexact
-live 1 -f webm opus.webm`).

`mono-8k.mp3` is the `kMp3` input of Gufo's `tests/core/audio_decode_test.cpp`:
1.66 s of a 440 Hz sine at 8 kHz, mono MP3 at 8 kbit/s without a Xing/Info
header.

The other files cover each codec the decoder reads, for the comparison with
Gufo's C++ decoder (`tests/cpp_parity.rs`). They were generated with
FFmpeg 8.0.1 (the same command twice gives the same bytes):

```sh
st='aevalsrc=0.5*sin(2*PI*440*t)|0.3*sin(2*PI*660*t+1)'
mo='aevalsrc=0.6*sin(2*PI*523.25*t)'
gen() { src=$1 out=$2; shift 2; ffmpeg -v error -f lavfi -i "$src" \
  -fflags +bitexact -flags:a +bitexact -map_metadata -1 "$@" -y "$out"; }
gen "$st:s=22050:d=0.3" ima-adpcm.wav -c:a adpcm_ima_wav
gen "$mo:s=11025:d=0.5" ms-adpcm.wav -c:a adpcm_ms
gen "$mo:s=8000:d=0.25" pcm-u8.wav -c:a pcm_u8
gen "$mo:s=8000:d=0.25" alaw.wav -c:a pcm_alaw
gen "$mo:s=8000:d=0.25" mulaw.wav -c:a pcm_mulaw
gen "$mo:s=16000:d=0.05" float64.wav -c:a pcm_f64le
gen "$st:s=44100:d=0.1" stereo-24bit.flac -c:a flac -sample_fmt s32 -bits_per_raw_sample 24
gen "$st:s=44100:d=0.5" stereo-xing.mp3 -c:a libmp3lame -b:a 64k
gen "$mo:s=32000:d=0.5" mono.mp2 -c:a mp2 -b:a 64k
gen "$st:s=22050:d=0.5" stereo-vorbis.ogg -c:a libvorbis
gen "$mo:s=48000:d=0.1" mono-opus.ogg -c:a libopus
```

## MP4, ADTS and HE-AAC

`aac-lc.m4a`, `aac-lc.aac`, `aac-lc-fragmented.mp4`, `alac.m4a`,
`he-aac.m4a`, `opus.mp4` and `sine-16k.wav` are Gufo 0.42.0's
`tests/fixtures/audio` files (#1966). `aac-lc.m4a`, `aac-lc.aac`,
`aac-lc-fragmented.mp4`, `alac.m4a` and `sine-16k.wav` hold one 0.5-second
440 Hz tone at 16 kHz. The AAC files share the same packets: the M4A's edit
list skips the 1,024 frames of priming and the end padding that ADTS and the
fragmented copy, which have no edit, keep. `opus.mp4` carries the Ogg Opus
packets of `kOpus` in `audio_decode_test` (`ogg_opus` in `tests/decode.rs`).
Gufo generated them with FFmpeg 9.0.2 (its AAC encoder):

```sh
ff='ffmpeg -v error -y'
$ff -f lavfi -i 'sine=frequency=440:sample_rate=16000:duration=0.5' \
  -c:a pcm_s16le sine-16k.wav
$ff -i sine-16k.wav -c:a aac -b:a 32k -fflags +bitexact -flags:a +bitexact \
  -map_metadata -1 aac-lc.m4a
$ff -i aac-lc.m4a -c copy -fflags +bitexact -map_metadata -1 -f adts aac-lc.aac
$ff -i aac-lc.m4a -c copy -fflags +bitexact -map_metadata -1 \
  -movflags frag_keyframe+empty_moov aac-lc-fragmented.mp4
$ff -i sine-16k.wav -c:a alac -fflags +bitexact -map_metadata -1 alac.m4a
$ff -i opus.ogg -c copy -fflags +bitexact -map_metadata -1 opus.mp4
```

`he-aac.m4a` is a 0.5-second 440 Hz tone at 32 kHz encoded as HE-AAC (SBR
over a 16 kHz AAC-LC core) at 24 kbit/s by libfdk-aac 2.0.3 to ADTS, remuxed
to MP4 with `-c copy`, after which its implicit AudioSpecificConfig `14 08`
was replaced by the explicit HE-AAC form `2c 0a 88 00` (object type 5, core
16 kHz mono, SBR at 32 kHz), with every enclosing box and descriptor length
grown by two bytes. FFmpeg and libfdk-aac read it as HE-AAC.

## C++ reference

`audio_decode_cpp.json` holds what Gufo 0.42.0's release build decodes from
every fixture, recorded with `../reference/cpp_audio_decode.cpp` (its header
gives the build command; the program makes no HIP call):

```sh
../reference/cpp_audio_decode aac-lc-fragmented.mp4 aac-lc.aac aac-lc.m4a \
  alac.m4a alaw.wav float64.wav he-aac.m4a ima-adpcm.wav mono-8k.mp3 \
  mono-opus.ogg mono.mp2 ms-adpcm.wav mulaw.wav opus.mp4 opus.webm pcm-u8.wav \
  sine-16k.wav stereo-24bit.flac stereo-vorbis.ogg stereo-xing.mp3 \
  vorbis-first.ogg vorbis-second.ogg vorbis-first.ogg+vorbis-second.ogg \
  > audio_decode_cpp.json
```

The 75 cases first recorded with Gufo 0.34.0's build (the files before
`opus.webm` and the MP4 section) are unchanged at 0.42.0.
