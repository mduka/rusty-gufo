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
Gufo 0.34.0's C++ decoder (`tests/cpp_parity.rs`). They were generated with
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

`audio_decode_cpp.json` holds what Gufo 0.34.0's release build decodes from
them, recorded with `../reference/cpp_audio_decode.cpp`:

```sh
../reference/cpp_audio_decode alaw.wav float64.wav ima-adpcm.wav mono-8k.mp3 \
  mono-opus.ogg mono.mp2 ms-adpcm.wav mulaw.wav pcm-u8.wav stereo-24bit.flac \
  stereo-vorbis.ogg stereo-xing.mp3 vorbis-first.ogg vorbis-second.ogg \
  vorbis-first.ogg+vorbis-second.ogg > audio_decode_cpp.json
```
