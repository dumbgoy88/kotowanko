# Translation

Owns: `translate/` (models, servers, prompts, validation), `services/translate.py` (sessions, history,
memory), `services/review.py` (polish pass), `services/glossary.py` + `japanese/names.py` (series names),
`japanese/idioms.py`, `evaluate.py` (chrF against an official track). Repo-wide rules: root `AGENTS.md`.

## How it fits
- `server.py`: translator ids → `TranslatorModel` (config `translators`); `ManagedServer` runs a loopback
  llama-server from `$XDG_DATA_HOME/kotowanko/runtime/`; `make_translator` picks the prompt format.
- `providers.py`: `PlamoTranslator` (PFML3 prompts with `glossary`/`context` elements, one line at a time,
  the default model) and `JsonBatchTranslator` (ID-keyed JSON batches for instruct models and the hosted CLIs).
- `hosted.py`: the user's `claude`/`codex` CLIs (`claude[:model]`, `codex[:model]` ids, kind `cli`): tools off,
  empty folder, JSON schema; `CliEndpoint` makes them look like an endpoint to `JsonBatchTranslator`.
- `protect.py`: inline tags round-trip as ⟦n⟧ placeholders; `validate.py` flags missing/moved ones (⚑).
- `units.py`: lines are joined into sentence units across segment breaks (" / " = speaker change).

## Rules and lessons
- Hosted (Claude/Codex) only after the user picks it for that run; the GUI needs the consent tick. Never a
  default translator, never listed by `list_models`.
- PLaMo ignores style/honorific/glossary *instructions*; feed names via its PFML `glossary` element.
  It still writes the romanised reading now and then, so `glossary.enforce_names` puts the glossary
  English back (and drops honorifics after a localised name) before a line is saved. Idiom
  hints were measured useless for PLaMo (it copies glosses) — they go to the review pass as notes.
- Automatic name entries were 31% right on eight anime episodes (judged): copies of one episode counted
  each name once per project, and numbers, laughs and misheard words became "names". `glossary.build` counts
  each media file once (`distinct_episodes`), drops `names.not_a_name`, and lists `names.suggest_only`
  entries switched off; ReazonSpeech hotwords take only yours, the looked-up cast, or high entries seen in
  2+ episodes. The rest of the wrong entries are misheard real names: only the cast list fixes those.
- The cast is asked about once per series before its first recognition: `cast_lookup.should_ask` / `decline`,
  `pipeline.series_to_ask`, GUI `cast_dialog.ask_cast`, CLI tip. A failed request is not a no. Nothing is sent before the
  user presses Search. Every first recognition takes the names through `pipeline.name_hints`.
- `kind: "vote"` (`services/vote.py`): local translators in turn on copies of the project, the medoid of each unit is
  kept. Only *different* models help; hosted ones never vote. Names are refreshed once from the real project (a copy
  would be remembered as another episode). `memory_shortfall_mib` decides who sits out: what a model has beyond the free
  VRAM is pinned RAM that no cgroup limit counts.
- llama-server needs `--cache-ram 0 --ctx-checkpoints 1`: its defaults grew PLaMo 8B past 8 GB of RAM in an episode.
- Chat models get line numbers, not ids (`JsonBatchTranslator.translate`); repeating ids was most of each reply. A
  translation model may still do far better in JSON batches than with its own one-line prompt (Index-Translate).
- llama-server is spawned from one long-lived thread (`server._spawn`) with PR_SET_PDEATHSIG; spawning from
  a job thread got it killed when the thread ended. Idle unload after `idle_hours` (watchdog, never mid-job).
- A manual English edit must survive "Translate missing"; edited Japanese marks English stale, never rewrites.
- Score changes with `kotowanko evaluate P --reference MEDIA` (chrF, 30 s windows) on ep01 *and* ep02;
  differences under ~0.5 chrF are noise. One reference is never "the" answer.

## Tests
`tests/fake_llm.py` is a loopback fake server. Relevant: `test_translate_service`, `test_plamo_prompt`,
`test_protect`, `test_hosted_translate`, `test_review`, `test_translation_memory`, `test_glossary`,
`test_names`, `test_ass_translation`, `test_cli_translate`, `test_idioms`, `test_markdown_strip`, `test_vote`.
