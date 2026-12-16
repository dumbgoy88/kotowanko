# Media

`probe.py` (ffprobe → `MediaInfo`/streams), `extract.py` (audio extraction with an exact timeline, cached).
Used by recognition (`asr/AGENTS.md`), songs and video export. Details: ARCHITECTURE.md "Time model".

## Rules and lessons
- Sample `n` maps to `origin + n / sample_rate`; FFmpeg runs with `-copyts` and an explicit `asetpts` rebase.
  Without `-copyts`, MPEG-TS silently lost a 0.49 s audio offset. Verified on MKV/MP4/TS fixtures with
  nonzero offsets and against an independent full decode (0.19 ms).
- The cache key covers source fingerprint, stream, range, filters, sample rate, channels and format version;
  change the version when the output changes. Mono 16 kHz keys must stay stable (existing caches).
- Source media is read-only: never write next to or over it. Arguments as arrays, never `shell=True`.

## Tests
`test_extract` (3 containers × 3 range starts), `test_timebase`.
