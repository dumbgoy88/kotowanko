# Benchmarks

Everything below is a **local measurement** on this machine: a Ryzen 9 7950X3D with 32 GB RAM,
with all recognition engines running on the CPU. Agreement between models is not treated as accuracy. Since
2026-12-21, Japanese caption tracks of streaming releases serve as a reference transcript (kana CER below).

## Haas trained further on anime, 2026-12-24

The user's library and public Japanese caption files: 331 episodes of 61 series (110 hours, 9% of the sounds corrected by
the captions), learned on the RX 9070 XT in 39 minutes. No test series and nothing related to one was in it. Labels: Haas's
own words wherever the captions have the same sounds (its punctuation stays), the captions' where they differ or Haas
wrote nothing. The recurrent text part is left alone; encoder and joint are trained, 70% of the change is kept.

**Through the app, episodes never used for training or for choosing anything**:

| | Before | Silence setting | **+ trained** |
|---|---|---|---|
| Caption episodes: sounds wrong | 13.42% | 12.94% | **12.09%** (better on all 8) |
| … captions missed, of 2,582 / stray lines | 315 / 23 | 292 / 24 | **233 / 15** |
| Fansub episodes: English on-screen | 36.99 | 37.79 | **38.30** |
| … 30 s windows / dialogue with nothing shown | 43.18 / 3.5% | 43.76 / 3.1% | **44.11 / 2.6%** |
| Four of those against Japanese captions | 9.6% | 9.2% | **8.3%** |

- **Names** (three name-heavy episodes with the cast known, recognised and translated afresh): a character named in the human
  subtitles is named in ours 69.6 → **83.2%** of the time (309 places); names no reference has 17 of 150 → 18 of 173.
- **With Best quality** (four translators vote, 6-9 minutes an episode), the eight fansub episodes: on-screen **40.3**, 30 s windows
  45.9 (39.0 and 45.1 with the hearing before today). On the three with independent human translations: ours 34.8, another
  human 37.1.
- **More material does not help**: 32, 74 and 100 hours and the average of the three (which ships) score 6.58-6.67% on 18
  episodes used for choosing, against 6.96% untrained. All of the change instead of 70%: 6.7-6.9%.
- What is left there is mostly characters' names (these runs had no cast) and spelling (わたし/私). Of 6,884 captions about 150
  with five or more sounds are still missing: background voices, songs, people talking over each other.
- **Without gain**: a fresh start of the text part after a pause (clearly worse), carrying the text over between
  pieces or starting with a sentence (the same), the separated voices as a pass that fills gaps (13.46 → 13.43%).
- **A language model as proofreader** (Gemma 4 26B sees the lines in order and may swap words for ones that sound nearly the
  same): ten episodes, 115 changes, words right 10,108 → 10,103. Not used.
- Two traps: on this card PyTorch's MIOpen convolutions overwrote weights in memory now and then (4 of 38 batches; none of 240
  with `torch.backends.cudnn.enabled = False`), and a scorer that takes "no caption here" from unsorted captions throws away lines.

## What Haas gets wrong, and a setting that helps, 2026-12-24

**Where its mistakes are** (eight caption episodes, 30,810 sounds; every sound given to its caption):

| | Captions | Sounds wrong | Share of all mistakes |
|---|---|---|---|
| With real words (3+ sounds of nouns, verbs …) | 1,961 | 10.1% | 68% |
| Shouts, laughter, fillers | 621 | 58.0% | 32% |
| Two captions at once | 37 | 55.3% | 6% |
| Voice quieter than the background | 206 | 34.5% | 11% |

- **It leaves out, it does not mishear**: 3,032 sounds dropped, 907 wrong, 277 added. 515 captions hold 59% of the mistakes.
- Of the 1,209 captions with every sound right, about 3% have a word written as another that sounds the same.

**"Nothing said here" has to win by more** (`silence_cost`, taken from the blank's score; only the decoding changes):

| First pass alone | Wrong | Real words | Missed | Dropped / added | Away |
|---|---|---|---|---|---|
| 0 (as Haas comes) | 13.92% | 10.01% | 392 | 3,558 / 133 | 13 |
| **1** | 13.25% | 9.63% | 353 | 3,095 / 215 | 15 |
| 2 | 13.84% | 10.18% | 300 | 2,605 / 661 | 42 |
| 3 / 4 / 6 | 18.9 / 26.8 / 36.7% | | | | |

With all three passes, 1 on the first only is best (12.72%, against 13.17% without; 12.83-12.93% when the later ones get
some too: they then write words over noises). Through the app itself, same eight episodes:

| | Wrong | Missed | Away |
|---|---|---|---|
| Before | 13.42% | 315 of 2,582 | 23 |
| **Shipped** | **12.94%** (better on 6, level on 1) | **292** | 24 |

**Episodes not used to choose it**: Japanese captions of four, 9.6 → 9.2% (better on three, 14.2 → 14.3% on the other). English on the eight
fansub episodes, both recognised and translated afresh: on-screen 36.99 → **37.79** (up on 7 of 8), 30 s windows
43.18 → 43.76, dialogue with nothing shown 3.5 → 3.1%.

**Not worth it**: Haas's uncompressed weights (four episodes: 13.68% against 13.34% for the compressed ones). Choosing word
by word between Haas and the old chain (ReazonSpeech, second listen, recheck): of 1,744 places where they differ the old one is
nearer in 279, and a perfect chooser would gain 1.4 points.

## Names in what Haas hears, 2026-12-23

**Haas ignored most of the names it was given.** Three name-heavy fansub episodes, recognised afresh and translated by
PLaMo, with and without the looked-up cast. "Named": wherever a human subtitle names a cast member, ours does within
1.5 s (309 places, every reference counted). "Stray": a cast name of ours that no reference has within 4 s.

| | Named | Stray |
|---|---|---|
| ReazonSpeech + second listen, no cast / cast | 47.9 / 68.9% | 7 / 17 |
| Haas, no cast / cast (as it was) | 53.1 / 55.7% | 7 / 8 |
| **Haas + cast, `heard_names`** | **69.6%** | 17 of 150, read one by one: all said in the Japanese, "you" in the references |

On-screen chrF is unchanged (mean 40.9 → 41.0), so that score does not see names. The older count of known-wrong
spellings says nothing about Haas: its list was made from ReazonSpeech's mistakes.

**Why, and what helps**: one lead was written as a similar family name 34 times out of 35, although the right one was
among the hints. Haas pulls gently (strength 1.25-2, weaker for longer lists) and its guard rejects much of the rest.
Eight caption episodes, each caption's own window, one pass, 185 spoken names (30,703 kana):

| | Right | Spelled right | Forced (3+ sounds) | Kana CER |
|---|---|---|---|---|
| No names | 107 | 73 | 0 | 14.00% |
| Before: strength 2, Haas's guard and ours | 123 | 119 | 2 | – |
| Strength 5, Haas's guard alone | 135 | 150 | 284 | 17.88% |
| Strength 5, our old check alone | 133 | 144 | 24 | 14.44% |
| **Strength 5, only the names, only where they sound alike** | **133** | **137** | **0** | 13.92% |

Strength 3.5: 129 / 127 / 0; 7: 131 / 135 / 1. Settings were chosen on these eight episodes; the three above were not used
for that, except to drop two kinds of mistakes seen there (grammar taken for a name, short names that sound like
everyday words) and to ask more of short names.

## Several translators vote; newer translators; a trained add-on, 2026-12-23

The Japanese is what Haas heard. *Screening*: the same 60 lines from each of the eight caption episodes, once from
the official captions ("perfect") and once from our lines. *Held out*: eight whole fansub episodes (3,469 lines), never
used for tuning. On-screen chrF / 30 s window chrF, against the English subtitle tracks. RX 9070 XT, 16 GB, about 11 GB
of it free.

| Translator | Perfect | Our lines | Held out | Better than PLaMo 8B on (held out) | 968 lines |
|---|---|---|---|---|---|
| PLaMo 3 translate 8B Q4 (default) | 37.7 / 44.0 | 34.5 / 41.5 | 37.2 / 43.3 | – | 88 s |
| PLaMo 3 translate 31B Q3 | 38.9 / 45.1 | 34.8 / 42.0 | 37.8 / 44.0 | 8 and 7 of 8 | 1,497 s |
| Index-Translate 35B-A3B IQ4 (JSON batches) | 37.2 / 43.6 | 34.9 / 42.8 | 36.9 / 43.3 | 3 and 3 | 251 s |
| Gemma 4 26B-A4B QAT Q4 (JSON batches) | 38.3 / 44.9 | 33.7 / 41.7 | 36.7 / 43.2 | 3 and 6 | 626 s, long ids |
| Hy-MT3 30B-A3B Q4 (best of two prompts) | 34.9 / 41.7 | 31.5 / 39.5 | – | – | 356 s |
| Muse Glimmer 1.5 30B Q4 (cannot stop thinking) | 37.1 / 43.5 | 32.7 / 40.5 | – | – | 1,847 s |
| vntl-gemma2 27B Q4 (its 37 broken lines replaced) | 33.9 / 38.9 | 30.3 / 37.6 | – | – | 2,319 s |
| PLaMo 8B + trained add-on (below) | 38.1 / 44.4 | 34.3 / 41.3 | 38.0 / 43.6 | 6 and 5 | 96 s |

Index-Translate one line at a time with its own prompt was much worse (35.1 / 41.9 perfect, 32.4 / 40.2 ours) than in
JSON batches that say some words may be misheard.

**Voting** (`services/vote.py`): each line's versions compared with each other, the one closest to the rest kept.

| Voters | Held out | Better on |
|---|---|---|
| PLaMo 8B, PLaMo 31B, Index, Gemma | 38.4 / 44.7 | 8 and 8 of 8 |
| PLaMo 8B, 8B + add-on, Index | 38.5 / 44.6 | 8 and 8 |
| **PLaMo 8B, 8B + add-on, Index, Gemma** | **39.0 / 45.1** | 8 and 8 |
| 31B, 8B + add-on, Index, Gemma | 39.1 / 45.3 | 8 and 8 |

- A vote favours the average wording, which chrF rewards. So it was also read blind, Japanese and official English
  beside two unlabelled versions. Vote of 31B/8B/Index/Gemma against 8B: 9 better, 4 worse, 27 even. The bold row
  against 8B: 15 better, 7 worse, 38 even. The add-on alone against 8B: 9 better, 8 worse, 28 even (closer to subtitle
  wording, not more often right).
- Eight sampled versions of PLaMo 8B voting: +0.1 / -0.1 (nothing). It is so certain that samples barely differ.
- Several lines per request for PLaMo 8B (4, 8, 16): never clearly better, up to twice as fast. Not used.
- As built, two held-out episodes (380 lines): 343 s, 36.5 / 45.0 → 39.6 / 49.0, and (421 lines) 455 s,
  43.6 / 46.1 → 45.0 / 47.5; at least 7.7 GB of RAM left free.

**A trained add-on (pilot).** LoRA (r 16) for PLaMo 8B from 73 episodes of other series in the user's library: what Haas
heard, paired by time with the English subtitle (17,621 pairs), in PLaMo's own prompt format with the lines before as
context. 49 minutes, 6.6 GB of GPU memory, a 77 MB file. On eight held-back series it picks the subtitle's next word
58.1 → 63.0% of the time. No test series was used.

Twice the material (144 episodes, 34,068 pairs, 94 minutes) was no better, so the first add-on stays. The gain on
held-back series had levelled off early (56.6 → 61.0%; another set of series, not comparable with the pilot's).

| | Perfect | Our lines | Held out |
|---|---|---|---|
| 8B + first add-on | 38.1 / 44.4 | 34.3 / 41.3 | 38.0 / 43.6 |
| 8B + second add-on | 37.5 / 43.8 | 34.6 / 41.4 | 37.9 / 43.4 |
| Vote with the first (the bold row above) | 40.2 / 46.2 | 35.7 / 43.4 | 39.0 / 45.1 |
| Vote with the second | 40.2 / 46.0 | 35.8 / 43.4 | 38.9 / 45.0 |
| Vote with both (five voters) | 40.0 / 46.2 | 35.9 / 43.4 | 39.2 / 45.2 |

Five voters against four, paired by window: +0.6 (-0.5 to +2.0) on our lines, -0.1 (-0.8 to +0.6) on perfect ones. Not
worth another pass.

**llama-server's memory.** By default it keeps old prompt states in RAM. PLaMo 8B over 200 lines: 4.6 GB at most, over 8 GB
within an episode; with `--cache-ram 0 --ctx-checkpoints 1` 0.5 GB, 22 → 19 s, the same English on all 200 lines.

## Anime against Japanese captions: the sweep, the centre channel, names, 2026-12-21

A new reference: streaming-service **Japanese caption tracks** in the user's library (eight episodes, six series:
A: a 5.1 office comedy ×2, B: a historical drama, C: a gag comedy ×2, D: a moe/horror show, E: a kids' web
show, F: a cat comedy). Scored on kana (UniDic readings): kana CER over the whole episode, and a caption cue counts as
missed when under 30% of its kana appear in our lines around it. Scripts and the full audit:
`scratch/audit/jaref/` (not in Git). Captions keep short exclamations fansubs drop, so this reference sees far
more missing dialogue than the fansub one (16% of cues with words missed after second listen, against 3.5%).

**Why lines go missing**: of 344 missed cues with words, 201 were never detected by any voice detector
(mostly shouts and exclamations under music), 42 were rejected by second listen, 101 heard too badly to match.
Precision was not the problem: 13 lines in 2,184 away from any caption.

**Sweep of undetected audio** (`second_listen.plan_sweep` / `sweep_rejects`): every stretch no line covers
(±0.3 s), cut into 2–8 s windows at the quietest 0.1 s, kept when two 0.1 s frames reach the quietest fifth of
the episode's lines; each heard by ReazonSpeech on the separated vocals and on the full audio; a line only when
both heard real words with ≥ 5 different kana and agree (kana similarity ≥ 0.6). Tuned on the fansub
episodes (56 of 89 whole missed lines back, none away from dialogue, 2 held-out episodes 17/33); then measured
here untouched, whole second listen against the shipped one:

| | A1 | A2 | B | C1 | C2 | D | E | F | Total |
|---|---|---|---|---|---|---|---|---|---|
| Missed cues, shipped | 42 | 32 | 25 | 83 | 153 | 136 | 13 | 96 | 580 / 2,582 |
| With the sweep (and B1/B2 fixes) | 37 | 25 | 25 | 68 | 123 | 97 | 8 | 75 | 458 |
| Lines added by the sweep | 4 | 5 | 0 | 13 | 20 | 25 | 5 | 13 | 85 |

Lines away from any caption: 13 before and after. Kana CER fell on 7 of 8 (D 34.9 → 29.6%, F 31.5 → 28.2%);
B 8.2 → 8.3%. Sweep lines checked by hand on one episode: 5 of 5 real
(one placed 3 s early: ReazonSpeech's first-word time on the full mix fell in silent vocals). Since then a
swept line is trimmed to the first and last 0.1 s of the separated voice as loud as the floor: start error
against the captions over all 81 sweep lines, median 0.89 → 0.24 s, over 1 s 37 → 14. The sweep costs ~20 s
of decoding an episode.

**What a viewer sees** (the eight fansub-referenced episodes of the sections below; the same recognition
projects, second listen of this branch, new lines translated by PLaMo; against the previous second listen):
on-screen chrF rose on 7 of 8 and held on the eighth, mean 32.9 → 33.5; dialogue time with a reference
subtitle and nothing of ours, worst episode 16% → 8% (on-screen 30.7 → 32.6), others unchanged or down 1–3
points. The sweep added 1–20 lines an episode.

**Name rules in translation** (the same projects, every machine line retranslated by PLaMo with the old and the
new automatic name rules; glossaries rebuilt from each episode alone): on-screen chrF unchanged (every episode
within 0.2). Uses of a known-wrong name spelling in the English (from the judged entries) 107 → 98, right
ones 199 → 199. Most of the rest is a lead misheard as an ordinary word with くん, which PLaMo romanises with
or without a glossary (35 uses in one episode): only recognition fixes that (cast hotwords, above).

**Looked-up cast, end to end** (three name-heavy fansub episodes, both arms recognised afresh with this
branch, then second listen and PLaMo; one arm with the AniList cast imported, which makes it guarded hotwords
and glossary entries): on-screen chrF 37.6 → 37.9, 33.3 → 33.4, 41.1 → 41.0 (noise). Uses of known-wrong
name spellings 61 → 36 and of right ones 83 → 109; on one episode the lead's name 5 → 28 and its misheard
form 19 → 4. (Recognising afresh scored 1.2 lower than the older projects on one of these episodes, which used
the earlier vocals threshold 0.4. Checked on the caption benchmark, whole pipeline with second listen: vocals
threshold 0.3 (shipped) missed 458 cues and put 13 lines away from captions, 0.4 missed 467 and 15; 0.4 was
better on one episode (D: 97 → 86), worse on four. 0.3 stays.)

**Where the 458 still-missed caption cues are**: 224 have a line of ours over them that was heard too badly
to match (consensus recognition helps there, below); 146 lie in sweep windows whose two hearings did not
agree (mostly sighs and vocalisations: anime-whisper as a third hearing recovered 7, not shipped); 26 in
gaps second listen rejected; 62 were never listened to again (49 of them four kana or fewer).

**B3 reverted**: the duplicate check counts scattered shared kana, which once dropped a real line. Counting
only runs of ≥ 3 let through 31 short words on four episodes heard in breaths between lines (すばらしい, 正解は,
二人), 2 of them real: the old check stays.

**Centre channel of 5.1 audio** (`media/extract.resolve_channel_mode`, now the default "auto"): whole pipeline
from the downmix vs from the centre channel (voices separated from it as before), then second listen:

| | A1 | A2 | 5.1 film (first 30 min) |
|---|---|---|---|
| Missed cues, downmix → centre | 40 → 31 | 31 → 25 | 65 → 59 |
| Kana CER, downmix → centre | 23.4 → 19.9% | 21.9 → 18.4% | 19.3 → 17.4% |
| Lines away from captions | 1 → 0 | 1 → 3 | 19 → 2 (opening song) |

**Recognisers with segmentation held fixed** (each caption cue ±0.3 s, separated vocals, 2,570 cues): kana CER
ReazonSpeech k2 17.6%, anime-whisper (n-gram block 5) 18.3%, Whisper large-v3 22.1% (empty on 7.4%),
Qwen3-ASR-1.7B 25.3% (21.5% on the full mix). No recogniser beats ReazonSpeech alone; keeping per cue the
hypothesis closest to the other two (medoid) gives 14.7% (ReazonSpeech + anime-whisper + Whisper) or 15.3%
(with Qwen3-ASR); best-of-three oracle 11.2%. Not shipped (cost: Whisper large-v3 > 2 CPU-hours for these cues).

**The editor's "accurate" preset** (Whisper large-v3 on the whole episode, no voice separation) on two of
these episodes, with its `hallucination_silence_threshold` of 2.0 / without it: E 43.0 / 40.1% kana CER,
23 / 21 of 72 cues missed; C1 37.0 / 36.9%, 146 / 149 of 399 missed. The threshold makes no clear difference
here (kept). Against vocals-first ReazonSpeech after second listen on the same episodes (E 29.1%, 8 missed;
C1 20.1%, 68 missed), Whisper on the full mix is far worse on anime: the editor default deserves a rethink.

**Consensus on our own lines** (`kotowanko consensus`, after the branch's second listen; each line ±0.3 s on
the vocals heard by anime-whisper and Whisper large-v3, the medoid kept):

| | A1 | A2 | B | C1 | C2 | D | E | F |
|---|---|---|---|---|---|---|---|---|
| Kana CER before → after | 22.4 → 18.2 | 20.2 → 17.3 | 8.3 → 7.7 | 20.1 → 18.8 | 26.2 → 25.4 | 29.6 → 27.7 | 29.1 → 24.6 | 28.2 → 24.1 |
| Missed cues | 37 → 30 | 25 → 20 | 25 → 24 | 68 → 66 | 123 → 118 | 97 → 90 | 8 → 6 | 75 → 57 |

Lower on all eight; missed cues 458 → 411; lines away from captions unchanged. Taking the consensus only on
the slower half of the lines (kana per second at or below the episode's median; chosen on these same
episodes among five cut-offs), pooled kana CER 20.1% instead
of 20.5% and missed cues 410 instead of 411, better or equal on six episodes: the shipped default (half the
cost); `--all` rechecks every line. What a viewer sees (the eight fansub episodes, consensus on the slower half, the
changed lines retranslated by PLaMo): on-screen chrF up on four (+0.9 to +1.5), level on four (within 0.2),
mean 33.4 → 34.0; the 30 s window score up on all eight. 12–17 min an episode. `--fast` packs several lines into each 30 s window for Whisper large-v3 (split back
by its timestamps; worse alone, 7.6 → 13.6% on one episode, as the tie-breaker close): on three episodes 24.0 /
6.7 / 20.5% instead of 23.6 / 7.2 / 18.7%, in about a third of the time (E 106 s, B 533 s, A1 310 s). The longer cues still missed inside rejected sweep windows are mostly
screams and laughter (ぎゃああああ, アハハハ). 17–43 min an episode with
12–16 threads (Whisper large-v3 heard every line then; it now skips the 35% where the first two agree).
Whisper large-v3-turbo is no faster here: each short line is padded to Whisper's 30 s window and the encoder
(the same size in turbo) dominates.

**Voice detectors** (share of caption dialogue time inside detected speech / detected seconds outside any
caption): Silero on the mix 0.4: 59.0% / 172 s; on the vocals 0.3 (shipped): 74.0% / 343 s; vocals 0.15:
83.5% / 687 s; TEN VAD on the vocals 0.75: 82.9% / 389 s. Stereo input to Spleeter and a 400 ms pad: no gain.

**TEN VAD** (optional pack `ten-vad`, Apache-2.0 with Agora's extra conditions; run by sherpa-onnx), end to end
from the same first pass, mix channel, against the shipped second listen (Silero 0.15 on the vocals):

| | A1 | A2 | B | C1 | C2 | D | E | F | Total |
|---|---|---|---|---|---|---|---|---|---|
| Missed cues, Silero 0.15 | 37 | 25 | 25 | 68 | 123 | 97 | 8 | 75 | 458 |
| TEN 0.5 finds second listen's gaps | 36 | 25 | 23 | 60 | 122 | 76 | 7 | 74 | **423** |
| Kana CER, Silero → TEN | 22.4 → 21.3 | 20.2 → 18.8 | 8.3 → 6.2 | 20.1 → 18.8 | 26.2 → 26.2 | 29.6 → 26.3 | 29.1 → 28.3 | 28.2 → 26.7 | 22.6 → 21.1 |

Lower or equal everywhere. TEN's tighter speech edges leave fewer slivers beside lines that are already there:
second listen added 13 lines on B instead of 44, yet missed fewer cues. Lines away from captions 13 → 18;
the five new ones are breaths and fillers (はあ, フッ) and two real uncaptioned words. TEN at 0.65 (A1, A2, B, C1)
missed more than at 0.5 (39/26/25/69 against 36/25/23/60); 0.35 (A1 only) missed 37 against 36, with a higher CER. As the
**first** pass's detector (0.75, replacing Silero 0.3) it missed fewer cues (A1 37 → 31, A2 25 → 23) but kana CER rose
(22.4 → 29.1%, 20.2 → 23.3%), so the first pass keeps Silero (perhaps its longer regions cut sentences badly; not tested).
Second listen uses TEN when the pack is installed.

**The whole default stack** (TEN second listen, then the automatic consensus recheck on the slower half):

| | A1 | A2 | B | C1 | C2 | D | E | F | Pooled |
|---|---|---|---|---|---|---|---|---|---|
| Kana CER, TEN → + recheck | 21.3 → 18.0 | 18.8 → 15.6 | 6.2 → 5.3 | 18.8 → 16.7 | 26.2 → 23.9 | 26.3 → 24.4 | 28.3 → 21.6 | 26.7 → 20.9 | 21.1 → 18.4 |
| Missed cues | 36 → 29 | 25 → 20 | 23 → 23 | 60 → 56 | 122 → 113 | 76 → 73 | 7 → 5 | 74 → 56 | 423 → 375 |

The gains add up: Silero second listen 22.6% / 458 missed; + recheck 20.1% / 410; TEN instead 21.1% / 423; both
18.4% / 375. Lines away from captions 18 → 18. 4–22 min an episode for the recheck (two episodes at a time).

**TEN second listen as the viewer sees it** (the eight fansub episodes; the same project with second listen run
again by each detector and every line retranslated by PLaMo, no recheck): on-screen chrF up on seven by 0.2–0.9 and
level on one, mean 33.5 → 34.0. Time with dialogue and nothing shown is the same in total (337 → 335 s over eight
episodes) but moves about: one episode 48 → 34 s, another 53 → 64 s. One run an arm, so single episodes are within
reach of chance; the direction is consistent.

**What is left of the 375 missed cues** (of 2,582): 222 are four kana or fewer (ah, eh, names called out); 123 longer
ones have a line of ours over them that was heard too badly to match; 30 longer ones have nothing at all (1.2% of
all cues). Finding speech is nearly done; hearing it right is what remains.

**How far from a human translation?** Same on-screen score, one human translation against another, and ours against
the same reference. On the three episodes whose translations look independent of each other: human 37.1, ours 30.6
(ten pairs). On the other four the human versions agree at 46–93, so they probably share a script and say nothing
about the ceiling. Dialogue time with nothing shown, all seven episodes with two or more references: human 4.5%,
ours 2.7%. (`scratch/tq/human.py`)

**Hearing or translating?** (2026-12-22) The eight caption episodes also carry real English subtitles (checked against
the dub's wording where there is one). PLaMo with the shipped settings translated three versions of each: our lines
(TEN + recheck), the official Japanese captions, and the captions with punctuation and spaces removed. Songs and
all-capitals sign text left out; times are each version's own, so the captions also bring hand-made timing.

| On-screen chrF | A1 | A2 | B | C1 | C2 | D | E | F | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Our lines | 25.7 | 33.2 | 35.6 | 31.9 | 29.1 | 23.7 | 31.1 | 29.7 | 30.0 |
| Captions, no punctuation | 30.7 | 39.2 | 37.8 | 36.7 | 34.4 | 28.4 | 45.5 | 34.4 | 35.9 |
| Captions | 31.0 | 40.8 | 38.6 | 37.1 | 37.2 | 29.9 | 50.9 | 36.5 | 37.8 |

- 30 s windows (mostly blind to timing): 41.1 / 43.7 / 45.1. Gain per window from perfect Japanese +3.6 (95% interval
  2.7–4.5), of which punctuation +1.1 (0.6–1.6). E is a three-minute short; without it on-screen is 29.9 → 35.9.
- Dialogue time with nothing shown: 5.1% → 0.8%.
- Where the on-screen gain comes from, by how much of the caption's kana we had: under 30% 14%, 30–90% 45%, 90–99%
  15%, all of it 27% (punctuation, timing and neighbouring lines, not separated).
- Only 11–20% of our lines have any punctuation, because ReazonSpeech writes none (but see below: adding it did not
  help). For scale, on one drama episode Claude instead of PLaMo gave +3.6 on 30 s windows.
  (`scratch/perfect/`)

**What would close that gap?** (same eight caption episodes and scores; translating our lines twice moves the mean by
0.03, single episodes by up to 0.3)

| | On-screen | 30 s windows |
|---|---|---|
| Our lines | 30.0 | 41.1 |
| + marks copied from the captions onto our words | 30.2 | 41.2 |
| + marks by grammar alone | 29.7 | 40.8 |
| The captions' cuts and times, words heard by our recognisers (agreed version) | 33.2 | 41.6 |
| Our cuts and times, the captions' words | 33.0 | 44.3 |
| Every line cut at its sentence ends | 29.7 | 41.0 |
| Only overlong lines cut (over 6 s or 28 characters): **shipped** | 30.0 | 41.3 |
| Lines that stop in mid-sentence joined to the next | 30.1 | 40.9 |
| … and short neighbours that fit in 4 s | 30.6 | 41.3 |

- **Punctuation is not the lever**: even the captions' own marks add almost nothing to words heard wrong. Not added.
- Words and cuts matter about equally on screen (+3 each, and they add up); on 30 s windows only the words do.
- **Overlong lines**: second listen and the recheck write whole lines, which were never cut (one of 18 s held seven
  captions), and ReazonSpeech's character times leave no gaps, so its lines were never cut at a pause. `services/
  line_cuts.py` cuts only lines too long for one subtitle: 30 s windows +0.3 (95% interval 0.0 to 0.6). On the
  eight fansub episodes, not used for tuning: 33.95 → 33.98 on-screen, 41.71 → 41.70.
- **Joining, not shipped**: joining short neighbours gained on the tuning episodes (+0.6 on-screen; 30 s windows
  +0.55, 0.1 to 1.0) but not on the fansub ones (+0.1; 30 s windows 41.7 → 41.5, lower on six of eight). Of its
  joins 56% are lines the captions also keep together.

## Haas-ja v1.5: the new first recogniser, 2026-12-22

Same eight caption episodes. **On the captions' own windows** (kana CER, pooled; "half-heard": the 769 cues where the
three-recogniser vote was 10-70% wrong, so that column flatters newcomers a little):

| | All | Half-heard |
|---|---|---|
| ReazonSpeech / anime-whisper / Whisper large-v3 | 17.6 / 18.3 / 22.1 | 29.6 / 31.5 / 36.3 |
| Those three, agreed version (the recheck) | 14.7 | 26.9 |
| Haas-ja on the vocals / on the full mix | 15.4 / **14.0** | 27.6 / **24.5** |
| Haas (mix) + ReazonSpeech + large-v3, agreed version | 13.6 | 24.2 |

whisper-ja-1.5B on every tenth cue of five episodes: 19.0 against Haas's 17.4 and ReazonSpeech's 21.7 there, at
about 3.4 s a cue; voting with Haas and ReazonSpeech 16.3. Not used.

**Whole episodes** (channel mix):

| | A1 | A2 | B | C1 | C2 | D | E | F | Pooled CER | Missed | Away |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ReazonSpeech + TEN second listen + recheck | 18.0 | 15.6 | 5.3 | 16.7 | 23.9 | 24.4 | 21.6 | 20.9 | 18.4 | 375 | 18 |
| Haas on Silero's speech (vocals 0.3) | 15.9 | 17.9 | 5.0 | 22.0 | 32.0 | 36.0 | 32.0 | 27.7 | 23.8 | 684 | 5 |
| Haas on TEN's speech (vocals 0.5) | 15.3 | 21.1 | 8.1 | 14.8 | 22.9 | 28.2 | 28.1 | 20.0 | 19.2 | 563 | 7 |
| Haas on everything, pieces ≤ 15 s | 14.0 | 10.3 | 4.0 | 12.1 | 19.3 | 20.6 | 19.3 | 18.2 | 14.7 | 413 | 16 |
| **Shipped: ≤ 25, then gaps from ≤ 15 and ≤ 8 s** | 11.9 | 9.8 | 4.2 | 11.9 | 17.5 | 19.8 | 19.5 | 16.1 | **13.7** | **320** | 25 |

- One pass each at ≤ 8 / 15 / 25 s: 15.4% / 395 missed, 14.7 / 413, 14.4 / 431. 1-2 minutes an episode for all three.
- Lines: cues sharing one of our lines 32 → 18%, cues cut in two 10 → 7%. Starts (lines beginning with the same
  sounds): within 0.3 s 85 → 88%, after moving Haas's words 0.4 s earlier (its decoder is that late: median 0.42 s,
  0.27-0.65). Timing from the full mix instead of the separated vocals: 83%, CER 14.0.
- Second listen after Haas, one episode (C1): 71 → 61 missed but CER 12.1 → 14.5. Not run.
- Silence padded around each piece: 16.7 → 20.4% on F, better only on E. None.
- Marks: 97% of its first-pass lines match the captions; those where the voice detector found no speech, 90%, so
  they are no longer marked. Lines only a later pass heard: 61%, or 36% where no speech was detected either; kept and
  flagged, because dropping the latter would lose 57 captions to avoid 17 stray lines.
- **Names as hints** (185 spoken names): right 107 → 123, spelled right 73 → 119 (ReazonSpeech: 93 right). A hint
  counts only where at least a third of the sounds agree with what was heard without it: names put where there were
  none 8 → 2.

**The English** (PLaMo, everything retranslated):

| | On-screen | 30 s windows |
|---|---|---|
| Caption episodes: before → Haas | 30.0 → 32.8 (up on all 8) | 41.1 → 43.4 (up on all 8; +2.2 a window, 95% interval 1.3 to 3.1) |
| … (perfect Japanese: the captions) | 37.8 | 45.1 |
| Fansub episodes, not used for tuning: before → Haas | 33.95 → 36.59 (up on all 8) | 41.71 → 43.34 (up on all 8) |

"Before" for the fansub episodes is TEN second listen without the recheck (which had added 0.6 on-screen there). Time
with dialogue and nothing shown 4.8 → 5.8% on those. Against independent human translations of three of them: human
37.1, ours 30.6 → 32.9. Half of the gain on screen came from one fix: the translator joined up to four lines of one
recognised piece, and Haas's pieces are 25 s long; a finished sentence now stands alone (31.4 → 32.8).

**How long a subtitle stays** (on-screen score / dialogue time with nothing shown; Haas's lines):

| Seconds after the voice | Caption episodes | Fansub episodes |
|---|---|---|
| 0.3 (before) | 32.8 / 6.4% | 36.6 / 5.4% |
| 0.5 | 33.2 / 5.1% | 36.9 / 4.3% |
| **0.8 (shipped)** | 33.4 / 4.1% | 37.1 / 3.4% |
| 1.2 | 33.6 / 3.2% | 37.2 / 2.8% |

ReazonSpeech's lines gain too (30.0 → 30.3, 34.0 → 34.4). Showing lines earlier than 0.2 s before the voice adds
about 0.15 more; later than that loses 0.3-0.4.

**A second opinion on Haas's lines: no.** Each line of the eight caption episodes heard once more by itself (0.3 s
either side) by Haas and ReazonSpeech: Haas's second hearing alone 17.2%, the agreed version of the three 16.2%, only
where the other two agree against it 14.4%, against 13.7% for its first hearing. On the captions' own windows the same
vote had looked like a gain (14.8 → 13.1%): with our lines, neighbouring words leak in, and Haas loses the 25 s of
context that make it good. Its own three passes voting: no change (14.8%).

**whisper-ja-1.5B beside Haas, on the same long pieces** (≤ 25 s, full mix, 4-8 minutes an episode; aligned to Haas's
lines by sound): in Haas's place 15.1%; used where it agrees with one of Haas's later passes against the first 13.6%;
vote of all 13.6%, against 13.7%. Filling Haas's gaps with it: 320 → 206-250 missed but CER 15.5-16.6%, and it writes
the sounds of adult games over breaths and noise. Not used.

**Gaps filled word by word** from Haas's later passes instead of line by line: 320 → 310-317 missed, CER 13.9-14.4%,
mostly fragments (この, 大). Not used.

**What Haas still misses** (2,582 cues): 64% are heard at least 90% right. Of the sounds not found, 43% are in cues
missed altogether; in a sample of 16 of the worst, most were laughter, panting and sound effects.

**A new episode through the real command** (`kotowanko subtitle`, 24 min, never used before): 205 s in all (131 s
recognition with voice separation, 18 s opening and ending, 51 s translation), 418 lines, nothing flagged.

**Names** (eight fansub episodes, 224 switched-on automatic entries judged by hand): 31% right before; copies
of one episode counted once, numbers/laughs/cut-off syllables dropped, doubtful kinds listed but off, possessive
removed: 43% right. Looked-up cast names as ReazonSpeech hotwords, three episodes: one lead heard right 5 → 31
times, but one sentence elsewhere was deleted on every biased run. Decoding each piece without hotwords too and
keeping the biased text only where it changed nothing but a name: 30 times, and the sentence stays (another surname
7 → 12 instead of 14). Costs a second decode of each piece when hotwords are used.

## Anime: second listen on the vocals, 2026-12-19

Report from the children's DVD episode: "missed a bunch of sentences". Cause: second listen ran its sensitive
voice detector on the full mix, where music hides voices (on that episode 517 s of speech on the mix, 861 s on
the separated vocals), and it skipped any detected stretch that was 35% covered by a line, so a sentence right
after a line was never heard. It added 8 lines there. Every stretch the first pass detected did get a line.

Change (`services/second_listen.py`): when recognition was vocals-first, second listen hears the vocals with a
more sensitive detector (threshold 0.15); every uncovered part ≥ 0.5 s is a gap; ReazonSpeech hears gaps first
and Whisper only the gaps with no real words (≥ 1 s) and thin lines; a gap that re-hears a line within 2 s is
dropped. Same eight episodes (A–H), recognition unchanged, measured after opening/ending marking.

Seconds where a reference subtitle shows dialogue and we show nothing:

| | A | B | C | D | E | F | G | H | Total |
|---|---|---|---|---|---|---|---|---|---|
| No second listen | 82.8 | 34.0 | 72.5 | 111.5 | 34.8 | 139.5 | 108.2 | 74.2 | 657.5 |
| Old second listen | 80.2 | 32.0 | 66.5 | 105.2 | 31.5 | 137.0 | 96.0 | 68.0 | 616.4 |
| New | 58.2 | 24.5 | 43.2 | 88.8 | 28.0 | 106.8 | 68.8 | 51.8 | 469.9 |

Lines added outside the songs: old 42 (38 while a reference shows dialogue), new 406 (372, 92%). Most of the
other 34: gasps and sighs the fansubs leave out, an ending that differs between episodes, and "ピッ" (a beep,
24 times, 18 of them over speech): now treated as a filler. On-screen chrF mean 32.35 → 32.6 (old) → 32.7 (new),
30 s window 40.4 → 40.7 → 41.2; lower than the old pass on D (28.6 → 28.4) and E (36.8 → 36.3). The recovered
lines are short and often misheard (いただ, すてきた), so the score barely moves; the viewer sees a line where
there was nothing. 157–228 s an episode (old 111–190 s); Whisper on every gap took 555 s and decided nothing.

## Anime: opening/ending songs and kana nouns, 2026-12-19

**Opening and ending found by audio shared with sibling episodes** (`services/theme_songs.py`). Each episode's
audio fingerprint (Philips method, numpy, ~10 s an episode) compared with up to 4 sibling episodes; audio
shared with at least 2 of them for 20 s or more is the opening/ending. Checked against the English subtitle
tracks of the same eight episodes (A–H as above), whose song lines are styled apart from dialogue:

| Episode | Found | Reference dialogue inside | Reference song lines inside |
|---|---|---|---|
| A | 0:00–1:28, 22:10–23:39 | 0 of 1085 s | 338 of 338 s |
| B | 1:18–2:47, 23:54–25:23 | 0 of 1110 s | 191 of 222 s |
| C | 2:09–3:37, 22:11–23:40 | 0 of 990 s | 148 of 148 s |
| D | 0:40–2:09, 22:11–23:40 | 0 of 891 s | 763 of 764 s |
| E | 22:21–23:40 | 0 of 1018 s | (no song lines) |
| F | 0:40–2:10 | 0 of 688 s | 333 of 632 s (ending differs) |
| G | 2:31–4:01 | 0 of 854 s | (no song lines) |
| H | 2:08–3:37, 22:10–23:40 | 0 of 868 s | 488 of 490 s |

No dialogue was marked. On a children's anime DVD (four episodes per disc, no reference) both songs were found
in all four episodes, within ~1 s of the disc's chapter marks; chromaprint's `fpcalc` started the ending 11 s
early (over a spoken line), so the fingerprint is our own. Before this, each misheard lyric line became a
confident English line. Marked lines keep the Japanese as heard and show ♪ in translated tracks.
Episode B's series was missed at first: "Show 03 - Title, Part 1" kept the title in the series name (fixed).

**Usual kanji for hiragana nouns, translator input only** (`japanese/spelling.py`). The recogniser writes many
nouns in hiragana on a children's show; PLaMo read もしこのなかのだれかがはんにんだとしたら as "if someone in here
killed Han?". Hint on (はんにん → 犯人 only when JMdict calls it common and not usually kana), on-screen chrF:

| | A | B | C | D | E | F | G | H | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Off | 29.7 | 38.4 | 26.1 | 28.0 | 36.9 | 29.0 | 30.7 | 39.4 | 32.3 |
| On | 29.7 | 38.4 | 26.1 | 28.2 | 36.8 | 29.3 | 30.9 | 39.4 | 32.4 |

It touches 2–7% of lines on these shows (their recognised text is mostly kanji already): neutral. On the
children's episode it touched 32 lines; by my judgement (no reference) 5 better ("culprit" for "killed Han"
twice, "carpentry tools", "jewel box", "went through so much trouble" for "I'm gonna work hard"), 2 worse
(split sentences that shifted), the rest the same. Shipped on, local translators only.

## Anime: music before voice detection, 2026-12-18

Eight anime episodes from the user's library (comedy, wordplay-heavy comedy, slice of life, drama; Japanese
audio, stereo), each with one to three independent English **subtitle** tracks as references (fansubs and
official subs; never a dub). Six were used while deciding, two were held out until the end. Recognition, then
PLaMo-3-translate-8B with current defaults.

New score, **on-screen chrF**: every 0.25 s where a reference shows dialogue, chrF of what we show at that moment
against what each reference shows, best reference taken. Unlike 30 s windows it sees English on the wrong
subtitle and lines with no subtitle. Scale: one fansub scored against another on the same episode got 31.3.
"Blank" is the share of reference dialogue time where we show nothing; in every case checked it was speech the
recogniser never heard (no Japanese line at all), not a translation gap. Script: `scratch/tq/onscreen.py`.

| Episode (genre) | Whisper "accurate" (editor) | ReazonSpeech (one-step, before) | **Vocals first, VAD 0.3** |
|---|---|---|---|
| A rakugo comedy | **30.4** (4% blank) | 27.6 (14%) | 29.2 (8%) |
| B wordplay-heavy talk | 37.0 (4%) | 37.4 (6%) | **37.5** (3%)¹ |
| C satire | 22.6 (7%) | 22.6 (20%) | **25.5** (7%) |
| D deadpan comedy | 25.1 (11%) | 25.3 (16%) | **27.3** (11%) |
| E drama | 33.0 (5%) | **36.5** (4%) | 36.3 (3%)¹ |
| F romcom | 22.1 (10%) | 22.1 (**39%**) | **29.7** (21%) |
| Mean of the six | 28.4 | 28.6 | **30.9** |
| G comedy (held out) | — | 27.3 (23%) | **30.4** (12%) |
| H romcom (held out) | — | 33.8 (19%) | **39.1** (8%) |

¹ VAD threshold 0.4 on vocals (0.3 was only run on A, C, D, F: +0.4 on average, fewer blanks on all four).

ReazonSpeech only hears what the Silero voice detector marks as speech, and over background music it marked
~6 of 23½ minutes on F (none of a 33 s exchange, even at threshold 0.25). Separating the voices with Spleeter
first (~45–60 s an episode on the CPU) halved the missed dialogue and raised the score on 7 of 8 episodes.
Whisper misses less because its detector merges speech into 30 s chunks it then transcribes whole, but it is
6× slower and scored lower. Shipped: the `reazon` preset separates first when the separation pack (35 MB) is
installed; the real command reproduced H exactly (39.1, 8% blank).

Also measured, not shipped: joining subtitle pieces into a sentence only where the first piece cannot end a
sentence (a recognised segment can hold several speakers, and the joined English then lands a line off):
28.4 → 28.1 (Whisper) and 28.6 → 28.6 (ReazonSpeech); translating every piece alone: 28.0. Second listen on
three episodes: +0.2/+1.6/+0.8, blanks 11→10, 10→10, 7→6%: it mostly lengthens existing lines.

## Recognition presets, 2026-12-13

Input: Trillion Game episode 1 (AAC stereo, 44.1 kHz), range 03:00–05:00 (120 s). Each preset
ran once with a fresh project, sequentially, at 16 threads. The runs were done by the Codex test agent and
reviewed by Claude. Raw data is in `scratch/bench/results.json`, which is not in Git.

| Preset | Model | Wall s | ASR s | RTF | Peak RSS MiB | Segments | Flagged (heuristic) |
|---|---|---:|---:|---:|---:|---:|---:|
| zoomies | Whisper small int8 | 4.28 | 3.73 | 0.024 | 764 | 33 | 5 |
| balanced | Whisper large-v3 int8 | 21.28 | 20.91 | 0.136 | 3050 | 24 | 3 |
| accurate | Whisper large-v3 int8 | 20.33 | 19.88 | 0.135 | 3051 | 24 | 3 |
| reazon | ReazonSpeech k2 v2 fp32 | 5.82 | 4.83 | 0.031 | 959 | 26 | 0 |

RTF is decode time divided by audio duration. Reazon's ASR time excludes its separate Silero VAD pass.
At this stage balanced and accurate differ only in hallucination-silence handling, so on this range their output matched.

### Timing against an independent reference
Each segment start is compared with the nearest English fansub cue start in the same range
(34 cues). Fansub timing is approximate and includes deliberate lead-in.

| Preset | Starts within 1 s of a cue | Median offset ms | IQR ms |
|---|---:|---:|---:|
| zoomies | 66.7 % | +130 | 1030 |
| balanced / accurate | 83.3 % | +120 | 730 |
| reazon | 76.9 % | +158 | 245 |

### Extraction sync
- Synthetic MKV/MP4/TS clips with a +0.5 s audio offset, at range starts 0, 1 and 2.7 s: every
  beep landed within 0.1 ms (detector resolution) of its expected time (`tests/test_extract.py`).
- On the real episode, the cached extraction at 03:00 was cross-correlated against an independent
  full decode from 0 with no seek. The best lag was 3 samples (0.19 ms) and correlation 0.969;
  the residual comes from the soxr resampler phase.

### Qualitative notes, first lines
- `元金で` (large-v3) vs `現金で` (ReazonSpeech): ReazonSpeech is right, and this is a motivating
  case for candidate comparison (milestone 5). The heuristic `weak_words` flag marked `元`.
- Whisper small produced a loop (`ああああああ`) and a misreading (`コンセーキ`).
- large-v3 merges several utterances into lines of about 10 s, so subtitle segmentation is still
  needed (milestones 3 and 6).

## Doctor inference, synthetic 3 s tone
| Model | Load s | RTF | Peak RSS MiB | Output (a hallucination, as expected on a non-speech tone) |
|---|---:|---:|---:|---|
| large-v3 | 3.25 | 0.82* | 3039 | ご視聴ありがとうございました (flagged `suspect_phrase`) |
| small | 0.51 | 0.22* | 567 | んんんん… (flagged `loop`) |
| reazon k2 | 1.00 | 0.03 | 887 | はい |

*Short inputs are dominated by fixed overhead, so this RTF is not representative.

## Recognition engine × translation context, Trillion Game ep01–02, 2026-12-13

These were full episodes: recognition, then subtitle split with VAD clip, sentence units and PLaMo. Scores come from
`kotowanko evaluate` against the embedded English track (one human translation, not ground truth). Raw
data: `scratch/eval2/RESULTS.md` (not in Git).

| Config | Mean chrF | Starts ≤0.5 s | On-screen precision | Recognition wall time |
|---|---:|---:|---:|---:|
| ReazonSpeech, context 20 | **41.54** | **74.7%** | **88.7%** | **55 s** |
| ReazonSpeech, context 6 | 41.49 | 74.9% | 88.7% | 55 s |
| Whisper large-v3, context 20 | 41.23 | 47.8% | 75.2% | 325 s |
| Whisper large-v3, context 6 | 41.06 | 47.7% | 75.2% | 325 s |

ReazonSpeech won ep01 by about 2 chrF, and Whisper won ep02 by about 1.3, so the text difference is small. Timing and speed
are not close. Of 10 chosen disagreements, 7 favoured ReazonSpeech (お年玉, 死角, 計算高い…) and 3 favoured
Whisper (待って, ありがとう, 100兆).

### Follow-ups on the ReazonSpeech projects

| Change | ep01 | ep02 |
|---|---|---|
| Cross-segment sentence units (chrF) | 42.73 → 42.77 | 40.35 → 40.00 |
| Display lead-in 0.2 s (starts ≤0.5 s) | 72.4% → 80.1% (median +34 ms) | 77.0% → 77.8% (median −8 ms) |

| Lead-in | 0 | 0.1 s | 0.2 s | 0.3 s |
|---|---:|---:|---:|---:|
| ep01 starts ≤0.5 s | 72.4% | 76.1% | 80.1% | 81.6% |
| ep02 starts ≤0.5 s | 77.0% | 77.1% | 77.8% | 78.7% |

0.2 s was chosen over 0.3 s because of diminishing returns and earlier-than-speech cues. The 0.2 s lead-in kept
on-screen recall at 92.3% and precision at 87.2% on ep01.
An offline fusion of the two recognisers (`scratch/eval/fusion_exp.py`) changed only 5–8 words per episode,
mostly noise, so crosscheck stays opt-in.

## Translator comparison: PLaMo-3-translate-8B vs Ministral-3-14B, 2026-12-13

Both used the same ReazonSpeech recognition of ep01–02 with current defaults: sentence units, 20 lines of context and
0.2 s lead-in. Scores are chrF against the embedded English track, in 30 s windows. Script: `scratch/eval/mini_eval.sh`.

| Translator | ep01 chrF | ep02 chrF | Translate time / episode | Notes |
|---|---:|---:|---:|---|
| PLaMo-3-translate-8B Q4_K_M | **42.95** | **40.09** | ~1 min | won 36 of 42 ep01 windows |
| Ministral-3-14B Q5_K_M, natural style | 37.10 | 36.50 | ~6 min | free paraphrase, markdown emphasis, 1 line/episode missing |
| Ministral-3-14B Q5_K_M, literal style | 39.12 | — | ~6 min | |

A side-by-side read agreed with the scores. Ministral is sometimes more idiomatic ("So basically, if you
had a trillion dollars..."), but it more often drifts from the meaning ("Our demands are the best in the
world" for 世界一わがままな男たち) and garbles names. PLaMo stays the default.

## Name glossary and PLaMo context, ep01–02, 2026-12-13

The glossary was built automatically from both episodes and had 6 names enabled (Haru, Gaku, Kiri, Dragon Bank, Kirika,
Mizuki). "Names as glossary" counts lines containing an enabled name whose English uses that spelling.

| Setting | ep01 chrF | ep02 chrF | Names as glossary (ep01 / ep02) |
|---|---:|---:|---:|
| no glossary (baseline) | 42.95 | 40.09 | 19/20 · 22/22 |
| glossary | **43.06** | 40.14 | **20/20** · 22/22 |
| glossary + scene note ("TV drama…, ASR transcript") | 42.69 | **40.24** | — |

On these episodes PLaMo was already consistent, so the glossary mostly guards against drift in later episodes and
noisier recognition. The scene note was within noise, so it is off by default (`--scene`). The direct PFML3 prompt is
byte-identical to the chat template when there is no glossary or context. On 40 lines, 3 outputs still differed:
repeated requests gave identical text, so the differences were GPU nondeterminism from prompt-cache reuse.

## Idiom hints and the review pass, 2026-12-15

Same ReazonSpeech recognition of Trillion Game ep01–02 as above, translated by PLaMo with `--names use`
(the baseline below differs slightly from earlier tables because of GPU nondeterminism and newer code). chrF
against the embedded English track in 30 s windows. Scratch copies: `scratch/idioms/`.

**Idiom hints to PLaMo (JMdict idiom/proverb/yojijukugo/slang meanings in the PFML3 glossary).** chrF 43.07 →
43.16 (ep01) and 41.01 → 41.22 (ep02): noise. Only 3 hint lines per episode on this drama, 11 over ep01, ep02
and the Kaze wo Nuke OVA. PLaMo copied the hint wording into the subtitle in 4 of the 11 ("goddamn idiot;
moron", "He's to lead;", "take off your hat to me"), and helped clearly once (お祈りメール → rejection emails).
So hints are **not** given to PLaMo; they go to the review pass. JMdict "expressions" were also tried and
dropped: their first gloss is often the wrong sense (そういう → "which reminds me", 三番 → "toilet").

**Review pass (`kotowanko review`).** The reviewer sees scenes of 60 lines with 8 lines of context either
side, the names glossary and idiom notes, and returns only the lines it changes.

| Reviewer | ep01 chrF | ep02 chrF | Lines changed ep01 / ep02 | Flagged as misheard | Time / episode |
|---|---:|---:|---:|---:|---:|
| none (PLaMo draft) | 43.07 | 41.01 | — | — | — |
| Claude Opus 5.5 (CLI default) | **47.14** | **44.90** | 99 / 107 | 26 / 16 | ~55 s |
| Claude Sonnet 5.5 | 44.28 | 42.53 | 29 / 39 | 7 / 9 | 22–36 s |
| Codex (CLI default) | 43.68 | — | 120 | 24 | ~150 s |
| Qwen3-30B-A3B-Instruct-2507 Q4_K_M, local | 43.12 | 40.96 | 28 / 4 | 1 / 2 | 158 / 87 s |

Opus raised chrF in 27 of 42 windows on ep01 (lower in 6) and 26 of 43 on ep02 (lower in 9). The lower
windows read as boundary effects (a sentence re-split across subtitles moves words into the neighbouring
window) or equally good rewording, not new errors. Typical fixes: 開廷式 "court opening ceremony" → the
new-employee ceremony (a mishearing it flagged), やめてきた "left" → "quit", 両輪/片輪 rendered as the
two-wheels metaphor, お祈りメール → "rejection emails", 身重 "heavily pregnant" → "too big to move".
Without the rule "keep each line's meaning in that line", Codex moved words between neighbouring subtitles
and scored 41.79; with it, 43.68. Opus was unaffected by the rule (46.90 → 47.14).

The local Qwen3-30B-A3B reviewer brought nothing measurable. Its changes were mostly punctuation; one reversed the
meaning ("is there anyone who *wouldn't* help a classmate" → "would anyone actually help"), and it tried to
change 18 and 9 context-only lines, which validation refused. It does not fit 16 GB with the desktop running:
`--fit-memory` (llama-server `--fit on`, no mmap, 2048 batches) keeps part of it in RAM. With mmap and default
batches it read prompts at 51 tokens/s; without mmap and with large batches at ~2,500 tokens/s, generating at
~40 tokens/s on the RX 9070 XT.

**Claude as the translator (`translate --provider claude --model opus --force`).** Same ep01 recognition, the
Japanese translated by Opus directly (60-line scenes, 3 requests at a time, names, idiom notes): chrF **46.72**
(46.68 before " / " speaker changes became the preferred split point), 333 lines in 45 s, none flagged. That is
3.6 above PLaMo and 0.4 below PLaMo followed by the Opus polish (47.14), within window-boundary noise of it.
Read side by side it is more natural than PLaMo and it fixed the mishearing 航海ポイント → 後悔 ("That's the part
you regret?!"). Codex on 12 selected lines: 13 s (13 translated: one sentence continued into a 13th subtitle).

## Songs: recognition vs. pasted lyrics, 2026-12-15

One 5:23 anime song from 2006 (the user's copy, vocals separated by Spleeter), scored against its published lyric
sheet as kana by pronunciation, so kanji/kana spelling doesn't count. Sung English (KNOCK) excluded.

| Hearing | Kana error vs. the lyrics |
|---|---:|
| ReazonSpeech (Lyrics preset, the lines the editor shows) | 20% |
| Whisper large-v3 (the second hearing) | 12% |

**Whisper's words, ReazonSpeech's timing** (the Lyrics preset since this change): the editor lines went from
19.8% to 12.8% kana error. The second hearing's words replace a line where the two hearings are at least 30%
alike; ReazonSpeech's version stays as an alternative.

**Mel-Band RoFormer instead of Spleeter** (Kim Vocal 2, ONNX fp16 from audiojs/mel-roformer, MIT, 464 MB, CPU):

| Kana error | Spleeter | RoFormer |
|---|---:|---:|
| ReazonSpeech hearing | 19.8% | 15.8% |
| Whisper hearing | 12.1% | 12.1% |
| Editor lines | **12.8%** | 14.1% |
| Time for the song (5:23) | ~1 min | 9½ min |

RoFormer helps ReazonSpeech, not Whisper, which now writes the lines, so it stays opt-in
(`"lyrics": {"separator": "roformer"}`). There is no GPU onnxruntime in the environments.

**yohane** (Japan7, MIT; model NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn, CC BY-NC-SA 4.0, ~1.2 GB; CPU
PyTorch in a scratch environment), given the same Spleeter vocals and the sheet's romaji: 37 s to align the song.
No ground truth for syllable times exists, so both timings were scored against vocal onsets (spectral-flux peaks
of the separated vocals, mean+1.5σ, 394 onsets; random times as the baseline):

| Median distance to the nearest vocal onset | Syllables | Line starts |
|---|---:|---:|
| Ours (kana alignment, ReazonSpeech times) | 86 ms | 140 ms |
| Ours shifted +0.2 s | 72 ms | 41 ms |
| yohane | **40 ms** | **40 ms** |
| Random times | 229 ms | 149 ms |

Our line starts run ~0.22 s early (ReazonSpeech token times; one song, so the shift is not applied). yohane is
better per syllable, but it squeezed unheard sung-English lines (KNOCK ×3) into 0.4 s each.

**Built in** (`karaoke-timing` pack, same model, our kana spelled in romaji; same song, same scoring, sung
characters only):

| How the aligner was run | Syllables | Line starts |
|---|---:|---:|
| Our kana alignment alone | 85 ms | 140 ms |
| Each line in its own window (±0.3–1.0 s), model hears the window ±1.5 s | 64–66 ms | 29–47 ms |
| Each line in its own window, model hears 30 s stretches | 60 ms | 45–70 ms |
| All heard lines in one pass, model hears 30 s / 60 s / 120 s stretches | 60 / 60 / 45 ms | 60 / 50 / 45 ms |
| All heard lines in one pass, model hears the whole song (**shipped**) | **40 ms** | **30 ms** |

The model's output depends on long context (30 s stretches agree with the whole-song output on 90% of
frames, best offset 0, so not a stitching error; normalising loudness over the whole song changed nothing).
Leaving the unheard KNOCK lines out of the pass pulled the first syllable of the line after each chant
1–1.9 s early, into the chant; sending them too (their own timing kept) fixed that at the same scores, and
82% of line starts are within 100 ms of an onset. 38 s for the 5½-minute song on the CPU (Ryzen 9 7950X3D),
peak memory 7.5 GB.

**Second song** (3½ minutes, a lyrics-site paste with section labels, a "You might also like" list, a
watermark in place of one line, French refrains, and a 35 s sung part missing from the sheet). Same scoring:

| | Syllables | Line starts (within 100 ms) |
|---|---:|---:|
| As shipped before | 50 ms | 40 ms (89%) |
| Confident lines may move > 1.5 s, unlisted singing kept clear, digits and spaced phrases read | 50 ms | 40 ms (**96%**) |
| Song 1 with the same changes (no change) | 40 ms | 30 ms (82%) |

Our line placement had put two line starts in silence (an instrumental bridge, a pause) and the aligner found them
10 s and 2.3 s later with good scores (−0.7); the 1.5 s guard threw that away. Lines it was right to refuse
scored −1.8…−3.7, so a line scoring ≥ −1.2 may now move further. The missing part (1:51–2:27) is reported with
what was heard there; before, a refrain line was stretched over it (shown for 23 s). A constant shift of every
syllable does not help: best at 0 on song 1 and +0.05 s on song 2 (one 20 ms frame); +0.2 s doubles the median on both, so
the earlier +0.2 s idea is dropped. 52 s for the whole lyrics video with the project already recognised.

With the lyrics pasted (`services/lyric_align.py`): 96% of the lyric sounds lined up with heard ones. Line starts
timed from ReazonSpeech's per-character times; 18 of 22 Japanese lines start within 0.5 s of the recogniser's
own (VAD-clipped) line start, median 0.1 s. Whisper's word times were unusable as given: it stamps a
segment's first word where the previous segment ended (幸 at 21.6 s, せ at 27.0 s), which put lines up to 11 s
early until corrected. Filler removal on the Trillion Game opening: 6 of 18 lines dropped (はい ×5, あ).

## Japanese songs, 2026-12-26

Fansubbed episodes often carry karaoke with every syllable timed by hand. One episode for each show folder that has such a
track gave 69 different openings and endings of 1-1½ minutes (romaji with syllable times; the audio is the episode's, the
lyrics are compared by their sounds as letters). They stay outside Git (`scratch/jasong/`). 17 songs, and the two full
songs with lyric sheets, were used to choose; 20 others, one a show, only to check the result.

**The whole path, 20 songs not used to choose** (old: Spleeter, ReazonSpeech's lines with Whisper's words; new: as shipped):

| | Old | New |
|---|---:|---:|
| Sounds wrong / left out / added | 8.4 / 39.3 / 1.2% | 4.8 / 2.7 / 7.3% |
| Together | 48.9% | **14.9%** |
| Heard syllables within 0.1 / 0.3 s (19 songs) | 20 / 67% | **60 / 98%** |
| All sung syllables within 0.3 s | 34% | **89%** |

The 20th song's own subtitles are 1.1 s late throughout, so it is left out of the times. Fansub timing has small constant
shifts too (0.1 s on several songs). "Added" holds backing vocals the fansubber did not write down, and sung English,
which counts as wrong in every column. The rule for a stuck recogniser (below) came from one of these 20; without it the
total is about 21%.

**Songs that repeat.** The first version compared the two hearings by their words alone. On a full song whose verse comes
back it took one for the other, added 23 lines a second time and pushed their neighbours up to 38 s early; the openings
above hardly repeat, so nothing showed. Now sounds more than 10 s apart never match, and an added line the aligner cannot
find in the singing is dropped (the duplicates scored -2 to -7, real lines -0.5 to -2). Five songs of 4½ minutes joined
as A B A: 6.4% of the sounds wrong, 97% of the heard syllables within 0.3 s, 11 lines marked as doubtful instead of 81.

**Readings.** Lined up with the fansubbers' romaji, 35 songs showed which readings UniDic gets wrong for singing: 私 was
sung watashi 15 times and watakushi never, 明日 ashita six times and asu once. Those, 母さん and its kin ("Haha-san"), 木の下
and 一日 are corrected in `japanese/morph.py`; the numbers above include it (0.5 points).

**Who hears best** (the 13 songs all were run on; each alone, on RoFormer's vocals):

| | Wrong / left out / added | Together |
|---|---:|---:|
| Whisper large-v3, singing found by loudness (as for English) | 2.2 / 3.5 / 2.8% | **8.5%** |
| Haas | 2.9 / 4.8 / 2.6% | 10.3% |
| Whisper with the gaps only Haas heard filled in (**shipped**) | 2.4 / 2.0 / 3.2% (of 8.9%) | **7.6%** |

- Haas leaves out 37% of one fast song and Whisper 15% of a slow one, never the same parts. Voting line by line between
  them (and ReazonSpeech) was no better than Whisper alone. On Spleeter's vocals Haas left out 43% (six songs).
- Whisper writes "ご視聴ありがとうございました" over instrumental parts; such lines are dropped. On one song it repeated one
  sound for 220 characters; a passage like that gives way to what Haas heard there.
- RoFormer had been left out for Japanese because one song came out no better in total (12.1%): the total hid that wrong
  and missing sounds fell from 6 to 1.7% while the invented lines grew.

**Placing known lyrics** (12 songs, 2,358 syllables, the Japanese aligner over the whole song, given the right romaji):

| | Complete sheet | A quarter of the lines missing |
|---|---:|---:|
| Within 0.3 s, no wildcard | 97.3% (four songs) | 82% |
| **Wildcard at 0.5 a frame (shipped)** | **98.9%** | **98.7%** |

The missing part was reported in all 12, and nothing was claimed on complete sheets. A line's mean letter score says whether
it is right: 99.5% of the lines at -2 or better are within 0.3 s, 39% of those below. Lines heard the old way are timed as
well on Spleeter's vocals as on RoFormer's (61 and 60% within 0.1 s, four songs).

**Taking the singer out** (RoFormer's voices subtracted from the song): on a real song the voice that a second separation
finds during singing fell from -20 dB to -98 dB, the whole sound from -17.5 to -19.2 dB.

## English songs, 2026-12-25

The 20 English songs of JamendoLyrics (public, 5,693 words timed by hand; lyrics text of Jam-ALT for the word
errors), 3 to 5 minutes each, many genres. Error of each word's start; "in place" is within 0.3 s.

**Aligners** given the right lyrics, on the same five songs, vocals by Spleeter:

| Model | Median error | Within 0.1 s | In place |
|---|---:|---:|---:|
| **hcX02/echora-mms-300m-multilingual-lyrics-forced-aligner** (v8, tuned on lyrics) | **68 ms** | **65%** | **90%** |
| facebook/wav2vec2-large-960h-lv60-self | 75 ms | 62% | 88% |
| NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn (our Japanese one) | 81 ms | 60% | 86% |
| MahmoudAshraf/mms-300m-1130-forced-aligner (four of the songs) | 302 ms | 35% | 50% |

**Vocals** (Echora, all 20 songs):

| Separation | Median error | Within 0.1 s | In place | Within 1 s |
|---|---:|---:|---:|---:|
| Spleeter | 65 ms | 67% | 88% | 93% |
| **Mel-Band RoFormer** (shipped for English) | **55 ms** | **76%** | **94%** | **98%** |

The gain is in the hard songs (60 → 95%, 64 → 90%, 63 → 84% in place); two stay at 65% and 80%.

**RoFormer on the graphics card** (onnxruntime-webgpu 1.27, RX 9070 XT): 0.5 s a chunk against 7 s on the CPU, a
4:22 song in 50 s, about 4 GB of graphics memory; output equal to the CPU's to -121 dB.

**Lyrics with a part missing** (a stanza left out of every sheet; cost chosen on nine songs, same result on all 20). A
wildcard between the lines takes singing that is in none of them:

| | Complete sheet | Stanza missing | Missing part noticed |
|---|---:|---:|---:|
| No wildcard | 94.2% | 88.4% | – |
| **Wildcard at 0.5 a frame** | **94.3%** | **92.8%** | all songs checked (15), none claimed on complete sheets |

**Is the aligner sure?** Lines with a mean letter score of −2.5 or more (779 of 868): 96% of the words in place. Below:
73%, and one line in six off by more than 2 s. Those are flagged.

**Line ends**: the aligner's last letter is within 0.3 s for 85% of the lines (median +0.03 s). Holding the line for as
long as the voice stays loud gained little at best (84% against 81% on the first 68 line ends, down to -6 dB) and hurt
at every looser threshold (35% at the first one tried), so it is not done.

**Hearing the words** without a sheet (Whisper large-v3 on RoFormer vocals; word errors against the Jam-ALT lyrics).
Whisper's voice detector is made for speech and hid whole verses; where the separated voice is loud finds the singing:

| Words wrong | Five hard songs (used to choose) | The other 15 | All 20 | Of these: left out |
|---|---:|---:|---:|---:|
| Voice detector (Silero 0.3) | 47% | 26% | 30% | 20% |
| No detector | 32% | – | – | – |
| **Loud stretches** (30 dB under the loud parts, pauses up to 3 s; shipped) | **29%** | **21%** | **23%** | **11%** |
| HeartTranscriptor-oss (Whisper tuned on lyrics), best of the three ways | 38% | – | – | – |

**The whole path** on all 20 songs (saved hearings and letter scores through the app's own code): pasted lyrics 94% in
place (median 54 ms); with a stanza missing from the sheet 93%, the gap reported in every song and never on a complete
sheet; lyrics as heard 95% of the words it got right. Without the aligner pack, from Whisper's word times: 62% (229 ms).
Two songs of 3½ minutes from start to finish with the real models: 109 and 122 s.

## Series names as ReazonSpeech hotwords, 2026-12-13

Full ep01–02, ReazonSpeech, with hotwords ハル/ガク/ドラゴンバンク/キリカ/水樹 at score 1.5. Without hotwords the new decode
path is line-for-line identical to the stored runs (333 and 361 lines).

| | ep01 | ep02 |
|---|---|---|
| Changed lines | 6 | 3 |
| Names fixed | 岳っつったっけ → ガク…, お前 → ガクお前, おおハレー → おっハル, 天王寺陽 → 天王寺ハル | 岳さん → ガクさん |
| Side effects | くん → 君, やべえ → ヤベー | くん → 君, ハハハ → ハハ |
| Lines with ハル / ガク | 8→10 / 4→6 | 8→8 / 10→11 |
| chrF after translation, with names (vs no hotwords) | 43.10 (43.06) | 40.14 (40.14) |

A clip test at score 2.5 also changed unrelated spelling (ねェ → ねえ), so the score stays at 1.5. The control lines
中学, 入学/退学, 大学 and 平学 did not change at any score. Ep03 through the one-step command, with the glossary from
ep01–02: one re-recognition after キリカ and 桐姫 qualified, 127 s total, chrF 39.99.

## Translation, 2026-12-13

PLaMo-3-translate-8B Q4_K_M runs on llama.cpp (Koharu fork build `8c2c4c3`, Vulkan, RX 9070 XT, all layers offloaded).
Input: the 24 Japanese lines from the recognition run above, after one manual correction (元金→現金).

| Load s | Translate s (24 lines) | VRAM delta | Gen speed |
|---:|---:|---:|---:|
| 2.56 | 4.2 | +5191 MiB | ~94 tok/s (server log) |

Qualitative check against the English fansub track (a human translation, not ground truth): meaning
matched on most lines, for example 「なんだてめえ」→ "Who the hell are you?", identical to the fansub. The visible
errors trace back to recognition errors, not to translation: 落としたまま (should be お年玉) →
"kept everything I've dropped", and 視覚だった (should be 死角) → "It was visual". No formal
translation score has been computed yet.
