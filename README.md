## Experimental Setup

Each dermatologist agent comprised three component agents modeled on the initial dermatologic encounter. The textual agent (T) receives constructed history as a chart review and history taking analogue. The visual agent (V) processed clinical images similar to physical exam findings. Both agents reported their diagnostic impression and supportive findings independently once per case to the deliberator agent (D) without communication to any other agents. D mirrored  clinical reasoning integrating pertinent aspects from the history and examination reports. D was the only component to partake in panel discussion. At a case conference, a dermatologist presents and defends an impression while the underlying history and examination remains fixed, thereby limiting T and V reports to hold each panelist’s evidence constant to ensure revision to final diagnoses could be traced to the discussion rather than new or changed reports.

#### Stage 1: Single agent validation

To establish the accuracy of each information source alone and stability of each component across repeated runs, the T and V agents were each run [insert #] on every test case to output the standardized response structure as outlined above. This serves as a baseline for rate of answer changes and proportion of run-to-run variation which is necessary in mirroring real-world disagreements expected for stage 3. 

#### Stage 2: Dermatologist MAS validation

Stage 2 assessed the dermatologist MAS prior to the main experimental run of stage 3. The S agent was run [insert timex] on each of the Stage 1 report pairs, yielding five dermatologist MAS answers per case.  

#### Stage 3: Consensus group discussion

Stage 3 examines whether the number of deliberating agents changed how panelists revised their diagnosis and whether those revisions improved or reduced accuracy. Each dermatologist agent seated on a panel is referred to as a panelist, and each panel comprised one to four panelists and a chair. Stage 3 was run on all test-set disagreement cases and on a random sample of [N] test cases without disagreement, so that the effect of discussion could also be examined when panelists already agreed. Consensus panels are typically convened for cases in which independent impressions differ, and the disagreement cases therefore formed the primary analysis population

## Run Locally

Clone the project

```bash
  git clone https://github.com/DanielJ56/E1.git
```

Go to the project directory

```bash
  cd E1
```
Add your Anthropic API key in a `.env` file in the project root

```
ANTHROPIC_API_KEY=your-key-here
```

Install dependencies

```bash
  pip install -e .
```

Add the datasets (not included in the repo)

- Images → `data/images/scin/`, `data/images/pads/`, `data/images/mcrsl/`
- SCIN metadata → `data/cleaning/scin/scin_data_raw.csv`
- PADS metadata → `data/cleaning/pads/metadata.csv`
- MCRSL tables → `data/cleaning/mcrsl/*.xlsx`

Generate the clinical prompts

```bash
  python data/cleaning/scin/scin_text.py
  python data/cleaning/pads/pads_text.py
  python data/cleaning/mcrsl/mcrsl_text.py
```

Run an experiment

```bash
  python experiments/stage_1/run_stage_1.py
  python experiments/stage_1/run_stage_1.py
  python experiments/stage_1/run_stage_1.py
```
Run main to test discussion environment

```bash
  python main.py
```