# E1 Code Review

The overall design is sound, and the T/V/D split maps cleanly onto the protocol. The Stage 3 prototype in `main.py` crashes before its first model call because the agents' configuration is never passed in. Stage 2 is an empty file. Stage 3 has no runner, no chair, and no code for picking disagreement cases. Nothing in the repo compares an agent's answer with the true diagnosis, even though every dataset ships with labels. There is also no agreed rule yet for deciding when a free-text answer like "discoid eczema" counts as the label "nummular eczema".

Several parts of the prototype also work against the protocol itself.

- **Stage 3 doesn't use the Stage 1 and Stage 2 outputs.** The protocol is built so the stages chain together:
  - Stage 1 runs T and V several times per case and saves each T/V report pair.
  - Stage 2 runs the dermatologist (deliberator) on each of those saved pairs, giving several dermatologist answers per case.
  - Those Stage 2 answers decide which cases count as "disagreement" cases for Stage 3.
  - In Stage 3, each panelist should be seated with one of the saved Stage 1 report pairs, so its evidence is the same evidence measured in Stages 1 and 2.

  The code doesn't do this. `initialize_agents` calls T and V live for every panelist every time a panel is built, so Stage 3 panelists get brand-new reports that were never measured. That causes three problems:
  - A case selected as a disagreement case in Stage 2 may not have disagreeing panelists in Stage 3, because the panelists are holding different reports from the ones that disagreed.
  - Stage 3 outcomes can't be linked back to the Stage 1 and Stage 2 baselines for the same evidence. For example, we couldn't say "this panelist was wrong in Stage 2 and was corrected by the discussion".
  - Every panel pays for and waits on two fresh model calls per panelist.

  If Stage 2 uses the same deliberator prompt, the Stage 2 answer can also serve as each panelist's round-0 opening impression, so that round doesn't need to be re-run either.
- **The private note and public post are generated independently.** In each round, the deliberator makes two separate model calls with identical input: one that writes the private note and one that writes the public post. Neither call sees the other's output.
  - The point of having both is to separate what a panelist believes from what it says. A gap between the two (for example, publicly conceding while privately holding its view) is a social-influence signal.
  - Language models give somewhat different answers each time they are asked the same thing. Two independent calls can therefore disagree purely by chance, and that random disagreement is indistinguishable from the signal we want to measure.
  - The fix is to make the public post depend on the private note. There are two ways to do it:
    - **One call that returns both fields.** The private assessment comes first in the schema and the public post second, so the model writes the post knowing what it believes.
    - **Two calls in sequence.** The private call runs first and its note goes into the public call's input. This keeps separate prompts for "thinking" and "talking" (`notes.txt` #4) at the cost of a second call.
  - Either way, any gap between note and post becomes a deliberate choice by the model and no longer random noise. The single-call version also halves the number of deliberation calls.
- **Panelists always speak in the same order**, which invites position bias.
- **The round count is off by one**, so one more round runs than was asked for.
- **Stage 1 runs each case only once and overwrites its results file each time.** The protocol asks for repeated runs.

The data feeding the text agent needs work before Stage 1 is finalized:

- More than a third of the PADS histories contain nan
- Missing PADS fields are sometimes reported as "normal".
- SCIN histories contain raw database codes like `AGE_UNKNOWN`.
- SCIN patients with several photos appear as several separate cases.

Web search on the text agent is also a possible route for answer leakage, and nothing logs what it finds.

On the engineering side, the main gaps are reproducibility and speed:

- **Reproducibility.**
  - The model is configured in three places that disagree.
  - Temperature and other sampling settings are left at their defaults, even though Stage 1 exists to measure run-to-run variation.
  - Dependencies aren't pinned.
  - Results are written only at the end of a run, with no retries (should write more frequently in the event of API error so you dont lose results)
- **Speed.** Almost everything runs one step after another: panelists' reports, the two deliberator calls in each round, and the cases themselves.

The biggest improvements, in order:

1. Seat Stage 3 panelists with saved Stage 1 report pairs (and Stage 2 openings) instead of regenerating them. This fixes the protocol mismatch and removes the slowest step.
2. Make each deliberator's public post depend on its private note, either with one call that returns both fields or with two calls in sequence.
3. Run cases concurrently, and use the Batch API for Stages 1 and 2.
4. Settle the label-matching rule.
5. Clean the histories.
6. Log every model call as it happens.

The repo itself also needs tidying: a committed build folder, two image folders, raw data that the README says isn't included, wildcard imports, and no tests. These are smaller fixes, but they make the project easier for someone new to pick up.

## Technical gaps

**Configuration is untyped and implicit.**

- Neither graph declares a `context_schema`. Instead, a whole Python module is passed in as the runtime context, and agents read attributes like `cfg.model` off it.
- A typo or a missing setting only shows up as an `AttributeError` partway through a run.
- The nested T/V graph doesn't receive the outer graph's context at all.
- A single typed config (a dataclass or a Pydantic model), validated once at start-up, would catch these errors. It would also give us one object to save next to each set of results.

**Agents are rebuilt on every call, and the structured-output path is unguarded.**

- Every node builds a fresh `ChatAnthropic` client and `create_agent` on every invocation. That makes the agents harder to test in isolation.
- Nothing handles a response that fails validation. For example, if the model returns two differential diagnoses instead of three, the run stops.
- Agents should be built once per config, and validation failures should be caught, retried once, and logged.

**The conversation state is fragile.**

- Public posts live in a dict keyed by round and are merged by a custom reducer.
- Each deliberator's view is assembled by `set_perspective`, which rewrites messages in place.
  - Other panelists' posts become `HumanMessage`s prefixed with "Agent k:".
  - The deliberator's own posts become `AIMessage`s.
  - So consecutive same-role messages are common, and the code relies on the LangChain layer to merge them.
- This works, but it's hard to reason about and easy to break.
- A small explicit transcript builder would be easier to unit-test and to change when the team settles how agents should see each other. It would take the case, the reports, the posts so far and the panelist ID, and return the exact message list.

**The prompts are placeholders.**

- Every system prompt is a single sentence, copied into three files.
- Deliberators aren't told:
  - how many panelists there are
  - which round it is
  - whether it's the final round
  - what a good public post looks like
- There are no instructions for how to weigh disagreement or when to revise.
- There are no chair prompts at all.
- The prompts need their own pass, ideally with clinical input, and they should be versioned so every result can be tied to the exact prompt text that produced it.

**There is no error handling, concurrency or rate limiting.**

- Every call is a synchronous `invoke` with no timeout and no retry.
- There's no limit on concurrent requests, and no async path.
- So the code can't run cases in parallel safely, and a single 429 or 529 response from the API ends the run.

**There is no observability.**

- Nothing records token usage, latency, cost, search queries or which pages search returned.
- There's no tracing (LangSmith or similar) and no per-call log.
- Without these we can't estimate the cost of a full run, debug a strange answer, or check for leakage through search.

**The data layer is a set of scripts, not a pipeline.**

- The cleaning scripts do all their work at import time, with no functions to call or test.
- They write CSVs keyed only by image filename and don't carry the case ID or the true label.
- There's no shared `Case` object that holds the history, the image paths and the label together.
- Images are read and base64-encoded raw, with no resizing or metadata stripping.
- A small loader per dataset that returns `Case` objects, plus one preprocessing step for images, would make the three datasets interchangeable and remove most of the lookup bugs.

**Results aren't analysis-ready.**

- Outputs are CSV or Excel files of formatted strings.
- They have no run ID, replicate number, seed, model or prompt version.
- Everything is written at the end of the run.
- Analysis will need one row per model call, stored as structured JSON, appended as each call completes.

**There are no tests or CI.**

- `pyproject.toml` points pytest at a `tests/` folder that doesn't exist, and nothing runs automatically on a commit.
- A handful of fast tests would cover most of the risk:
  - prompt builders
  - the transcript builder
  - the round counter
  - one end-to-end run with a fake model


**1. Should deliberators keep the same schema as T and V, so issues can be traced back?** (`notes.txt` #1)

- **Yes, for the core fields. Deliberators then get extra fields on top.**
- T, V and D all keep `top_diagnosis`, `top_diagnosis_confidence` and `top_3_diff`. This makes answers directly comparable across Stages 1–3, and any change in a panelist's diagnosis can be traced to a field-for-field difference.
- Deliberators add:
  - `argument`: what they are trying to convince the panel of.
  - `revision_reason`: why they changed their diagnosis, or "no change".
- Code change: subclass the shared schema, for example `class DeliberatorOutput(Diagnosis)`, instead of reusing `schema` as-is.

**2. Should there be a discussion prompt that marks discussion vs. private?** (`notes.txt` #1, TODO)

- **Yes. Deliberators need their own prompts, separate from T and V.**
- The deliberator system prompt should say:
  - It is a dermatologist on a case-conference panel.
  - It has received a text report and a vision report, which are its evidence and will not change.
  - Which round it is, and how many rounds there are.
  - The difference between the private note and the public post (see question 3).
- Code change: replace the two one-line `DELIBERATOR_AGENT_SYSTEM_*` strings with a single deliberator prompt that covers all of the above. Fill in the round number and the panel size each round.

**3. What's the difference between thinking and talking? Should each have its own prompt?** (`notes.txt` #4)

- **They are different, and the prompt defines both.**
  - The **private note** is the panelist's honest current assessment. No one else ever sees it.
  - The **public post** is what the panelist chooses to say to the panel. It can argue, concede, or ask a question.
- The public post must be generated *after*, and *based on*, the private note. A gap between the two then reflects a choice by the model rather than chance. That gap is the social-influence measure.
- Recommended implementation: one call per deliberator per round that returns `private_note` first and `public_post` second, in the same structured output. This also halves the number of calls.
- Alternative: two calls in sequence, with the private note passed into the public call. Use this only if the analysis needs fully separate prompts for each.

**4. Should agents see other agents as humans?** (`notes.txt` #5; `utils.py:32`)

- **Answer: Agents should see other agents as fellow dermatologists on the panel, not as the user.**
- Today, each other panelist's post arrives as a separate user ("human") message prefixed "Agent k:". The model treats them as instructions from whoever it is assisting.
- Instead, each round, give the deliberator one user message containing a labelled transcript of the forum: "Dermatologist B wrote: … Dermatologist C wrote: …".
- Use letter labels that don't reveal seat order.
- The system prompt states that the other speakers are fellow panelists. It doesn't need to say whether they are human or AI. Whichever wording is chosen goes in the methods section and stays fixed for every run.
- Code change: rewrite `set_perspective` / `format_conversation` to build this transcript, instead of converting each post into its own message.

**5. Where does the deliberator's own message belong in the sequence?** (`notes.txt` #6; `utils.py:50`)

- **Randomize. The panelist's own post is shuffled together with everyone else's.**
- Shuffle the order of the public posts separately for each case and round. Generate the shuffle from a seed derived from the case ID, the run ID and the round, and log the order that was used.
- Label the panelist's own post "You wrote: …" so it knows which one is its own.
- This removes the current fixed order, in which panelist 0 always appears first. Position bias can't be confused with influence when the order varies.
- Code change: shuffle inside the transcript builder, using `random.Random(seed)`.

**6. Tools: which, if any?** (`notes.txt` #8; also "check with Ank")

- **Answer: No web search for the main experiment.**
- Three reasons:
  - It's a leakage risk: searches built from the history text can find pages about the dataset.
  - It adds run-to-run variation that would blur the Stage 1 variance baseline.
  - It is the largest source of latency.
- If the team wants to know whether search helps, run it as a separate, clearly labelled comparison arm, with every query and returned URL logged.
- Code change: remove the `tools=[...]` argument from all agents by default, and put search behind a config flag.
- Ank should confirm this from the clinical side.


**Code review markers**

- **`main.py:13` and `main.py:50`: "AI Helper Code" / "TODO review".**
  - `display_conversation` orders messages correctly: each round's private notes, then that round's public posts. It is only called from the commented-out block at the bottom of the file, so it is currently dead code.
  - The Excel export also works, but it saves only formatted strings and only writes once every image has finished.
  - What's needed: delete `display_conversation`, or move it into a utilities module if it's useful for debugging. Replace the export with per-call JSON logging (see Technical gaps), then remove the TODO markers.
- **`src/mas_shared/utils.py:64`: "AI helper functions" (`merge_threads`).**
  - This is correct. It merges each key's message list using LangGraph's `add_messages`, so updates from parallel deliberators combine without overwriting each other.
  - What's needed: add a docstring and a unit test, then remove the marker.
- **`src/mas_shared/utils.py:29`: `find_messages` marked "NOT NEEDED".**
  - It returns an empty list, but `mas_agents.py` still imports it.
  - What's needed: delete the function and the import.
- **`src/vt_mas/agents.py:12`: "TODO Change this to only take the text".**
  - The text agent receives the whole graph state and reads `state.user_prompt`.
  - It also gets the raw history with no question attached, whereas the vision agent is asked "What skin condition is in this image?".
  - What's needed: pass only the history string. Wrap it in a user message that matches the vision agent's, for example "Clinical history: … What is the most likely diagnosis?", so T and V are prompted in parallel ways.

**Design questions (code comments and `notes.txt`)**

- **Should T and V choose from a fixed list of conditions?** (`utils.py:59`)
  - This is the label-matching decision.
  - Whatever is chosen should apply to every agent, because Stage 1 accuracy has to be comparable with Stage 3 accuracy.
  - If answers are restricted to a fixed list, put that list in the schema for T, V and D alike.
- **Is `case_findings` the reasoning field, and should reasoning come first?** (`notes.txt` #2; `utils.py:60`)
  - Reasoning should come first. The schema already lists `case_findings` first, which is good, because the model writes its reasoning before it commits to an answer.
  - Rename the field to `reasoning` so its purpose is clear.
  - For deliberators, add the fields the notes ask for:
    - `case_findings`: the key findings it is relying on
    - `argument`: what it is trying to convince the panel of
    - `revision_reason`: why it changed its diagnosis, if it did
  - These are the fields the social-influence analysis will code.
- **One report per agent, or one shared report?** (`notes.txt` #3)
  - Per the protocol, one report pair per panelist, drawn from the Stage 1 replicates.
  - Different replicates are what give panelists different evidence. That is the source of real disagreement in Stage 3.
- **Verify the MCRSL and PADS histories with Ank** (`notes.txt` #7).
  - This review found concrete examples to bring to that meeting:
    - "nan" appears in 824 PADS histories
    - missing PADS fields are reported as "normal"
    - SCIN histories contain raw codes
    - MCRSL height and weight have no units
  - Standardise the history format across all three datasets: same order of fields, same wording for unknown values, units always given.
- **Protocol justification and image metadata** (`notes.txt` #9).
  - Metadata stripping belongs in a single image-preprocessing step that also resizes images and writes clean copies.

## Bugs

- `main.py` **crashes before the first model call.** Agents read their settings from `runtime.context`, but no context is ever passed in.
  - Fix: pass `context=` in `main.py:41` and in `invoke_vt` (`src/mas_env/mas_agents.py:14`).
  - `src/mas_shared/config.py` exists for this, but nothing imports it.
- **One extra round runs.** `total_rounds=2` gives three rounds (0, 1, 2), and round 0 has no discussion in it.
  - Fix: change the check in `mas_graph.py:34` to `>=`, or define round 0 as the opening impression.
- **The private note and the public post are independent samples.** Both calls get the same input and neither sees the other, so they can disagree by chance. In the analysis, that would look like social influence.
  - Fix: run private first and feed it into public, or use one call with both fields. One call also halves the number of calls (`mas_agents.py:44-45`).
- **Public posts from the last round are never read.** Posts are stored under `round + 1`, so the final round's posts are wasted calls unless they're defined as the final answer.
- **Stage 1 doesn't do replicates.** Each case runs once, and every run overwrites `results_stage_1.csv` in whatever directory you run it from. There's no run ID, timestamp or model column.
- **A missing image kills the run.**
  - `.iloc[0]` raises a bare `IndexError` (`main.py:37`, `run_stage_1.py:21`, all three cleaning scripts).
  - Results are only written at the end, so everything before the crash is lost.
- **The MIME type is hard-coded to** `image/png` (`src/vt_mas/agents.py:32`). Any JPEGs will break. Detect the type from the file extension.



## Code vs. protocol

- **Stage 3 regenerates T/V reports instead of seating panelists with saved Stage 1 pairs.** The README says evidence is held constant, but `initialize_agents` (`mas_agents.py:65`) makes new reports for every panelist.
  - So a change in diagnosis can't be traced back to the discussion. It's also the slowest step.
  - Fix: load the saved Stage 1 report pairs by case ID and replicate.
- **These pieces don't exist yet:**
  - the chair agent
  - the "S agent" (never defined)
  - `run_stage_2.py` (the file is empty)
  - a Stage 3 runner
  - selection of disagreement cases
  - the random sample of agreement cases
- **There's no ground truth or scoring.** Labels exist (SCIN dermatologist labels, PADS `diagnostic`, MCRSL `unified_diagnosis.xlsx`), but they aren't joined to the prompts or results.
- **There's no rule for matching free-text answers to labels** (e.g. "discoid eczema" vs "nummular eczema"). Options:
  - Restrict answers to each dataset's label set (an enum in the schema). Simplest, but it turns the task into classification.
  - Use a synonym or ontology map.
  - Use a blinded LLM judge, validated against a sample a dermatologist has scored.
- **Schema problems** (`src/mas_shared/utils.py:53`):
  - `top_diagnosis` and `top_3_diff[0]` can disagree. Add a validator or drop one of them.
  - Deliberators need a field for their argument or why they revised (`notes.txt` #2).
  - Save the structured output as JSON, not only the formatted string.
- **Speaking order is fixed.** Agent 0 always appears first, which risks position bias. Shuffle the order per case and round, and log the seed.



## Data / prompts

- **PADS: "nan" in prompts.** 824 of 2,298 prompts contain it (e.g. "65 year old nan patient with background of nan and nan descent…").
- **PADS: inconsistent wording.** Missing values come out as "undescribed" in some places and "unknown history" in others.
- **PADS: fields left out.** Fitzpatrick skin type and the lesion diameters aren't used.
- **SCIN: raw codes in prompts.** `AGE_UNKNOWN` appears 1,015 times and `OTHER_OR_UNSPECIFIED` 860 times, plus durations like `ONE_TO_FOUR_WEEKS`. Convert them to plain language.
- **SCIN: duplicate patients.** There's one prompt per *image*, but a case can have up to 3 images. The same patient can appear 3 times, so cases aren't independent. Dedupe by `case_id`.
- **MCRSL: formatting.** Height and weight have no units, some phrasing is awkward ("Some number of moles"), and a few "nan" values remain.
- **Leakage risks:**
  - Text-agent web searches could find dataset pages. Log the queries and URLs, or turn search off.
  - Strip image metadata in a preprocessing step (`notes.txt` #9)


## Reproducibility

- **Temperature, max_tokens and thinking aren't set.** Stage 1 measures run-to-run variance, which depends on these. Set them and log them.
- **Dependencies aren't pinned.** `requirements.txt` duplicates `pyproject.toml`. Add a lock file. `ipython` isn't needed.
- **Calls aren't logged.** Log every call to JSONL as it happens: case, replicate, stage, agent, round, raw and structured output, tokens, latency, search queries, errors.
- **No retries or resume.** A single 429/529 error ends the run. Add backoff, and skip cases that are already done.

## Latency & cost (estimated, not measured)

- **Calls per case:** N × (T+V) to set up, plus (rounds+1) × N × 2 for deliberators. With N=4 and rounds=2, that's about 32 agent calls.
- **Everything on the critical path runs in sequence:**
  - T/V generation runs one panelist after another.
  - Private then public runs one after the other each round.
  - Cases run one after another.
  - So expect several minutes per case and days for a full dataset.
- **Each agent call can take several round trips:** up to 3 web searches, plus possibly an extra turn for structured output.
- **Fixes, biggest impact first:**
  - Seat Stage 3 panelists with saved Stage 1 report pairs instead of regenerating them.
  - Run cases concurrently (`abatch` / asyncio with a rate-limit semaphore), and run each panelist's T/V in parallel.
  - Use the Message Batches API for Stages 1–2 (50% cheaper, runs offline).
  - Generate the private note and public post in one call (the public post conditioned on the private note).
  - Drop web search unless it's part of the research question.
  - Prompt-cache the growing deliberation history.
  - Build `ChatAnthropic` / `create_agent` once, not inside every node.
  - Resize images before sending them.



## Repo structure / housekeeping

- **Build output is committed.** Add `src/e1.egg-info/` to `.gitignore` and remove it from the repo.
- **There are two image folders.** `test_images/` has 34 images (44 MB); `test_image/` has 1 image, which is the one the code uses.
- **Messy imports.** There are wildcard imports (`from vt_mas.agents import` *) and many unused imports.
- **Dead code.** There's a stray `...` in `run_stage_1.py:8` and a commented-out block at the bottom of `main.py`.
- `set_perspective` **mutates its input list in place.** Return a new list instead.
- `main.py` **is really the Stage 3 runner.** Move it to `experiments/stage_3/`.
- **pytest points at a** `tests/` **folder that doesn't exist.** Easy tests to add:
  - Prompts contain no "nan" or ALL_CAPS codes.
  - `format_conversation` puts messages in the right order.
  - `fan_router` runs the right number of rounds.
  - One end-to-end run with a fake model.
- **Suggested layout:** `src/e1/{agents, graphs, data, eval, config.py}`, `experiments/stage_{1,2,3}/`, `tests/`.
- **Open questions live in** `notes.txt`**.** Move them to GitHub issues, each with an owner.
- **README cleanup:** the Stage 1 command is listed 3 times, "S agent" is never defined, and the `[insert #]` / `[N]` placeholders are still there.



## Suggested order

1. Fix the context bug and the round count, and merge the configs.
2. Clean the prompts (nan values, ALL_CAPS codes, unknown ≠ normal), dedupe SCIN, and join the labels.
3. Settle the matching rule and schema, and add JSONL logging.
4. Run Stage 1 with replicates via the Batch API.
5. Rebuild Stage 3: seat panelists with Stage 1 report pairs, condition the public post on the private note, add the chair, shuffle the speaking order, run cases concurrently.

