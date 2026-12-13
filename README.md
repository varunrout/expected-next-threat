# Expected Next Threat (ENT)

**Can we identify where an attack is becoming dangerous before the ball gets there?**

An open-source football tracking model developed for the **PySport × SkillCorner Analytics Cup 2.0**.

## 1. The football problem

A defensive line can look compact while a runner moves into space behind it. A carrier can be in a low-threat position while a passing lane opens towards goal. By the time a line-breaking pass appears in event data, the opportunity to prevent it may have passed.

Traditional location-based expected threat (xT) values the ball's current position. Event-based analysis describes what subsequently happened. I wanted to investigate whether player movement, passing lanes and defensive pressure could reveal the danger developing *between* those events.

**Expected Next Threat (ENT)** estimates the value of what the attacking team is likely to do next. It updates every 0.2 seconds, forecasting the carrier's next action and its potential destination. A separate model estimates the probability of a shot or box entry within five seconds of the same team possession. A box entry requires the ball to reach the penalty area before possession ends.

For defensive analysts, ENT highlights moments worth reviewing before the decisive action, not just the outcome.

![An attacking sequence showing receiver probabilities, predicted carry position and the evolution of ENT](docs/figure1_moment.png)

*Figure 1. Sydney FC against Adelaide United. Circle size represents receiver probability; colour represents reception xT. The arrow and cloud show the predicted carry and its uncertainty. ENT rises before the ball reaches a more threatening location. In-sample illustration, not independent validation.*

## 2. Methodology

I use SkillCorner's 20 open A-League 2024/25 matches, combining XY tracking and dynamic events. Tracking features use current and historical positions, movement, defensive proximity and passing-lane geometry.

The engine combines three learned components:

- **Action:** probabilities of retaining possession, passing, shooting or losing the ball within one second, using carrier movement, pressure and receiver information.
- **Receiver:** a LightGBM model ranks available outfield teammates using their positions, movement, nearby defenders and passing lanes. Scores are normalised across candidates and calibrated.
- **Carry:** predicts the carrier's one-second displacement and associated uncertainty, integrating xT over the predicted destination distribution.

The outcomes are combined using a fitted 12 × 8 Markov xT grid and a distance-angle xG model:

```text
ENT = P(keep) × E[xT at carry destination]
    + P(pass) × Σj P(receiver = j) × xT at predicted reception
    + P(shot) × xG at current position
    + P(loss) × 0
```

The five-second danger model uses ball location, teammate xT, ENT and its recent trend. The approach builds on expected possession value (Fernández, Bornn and Cervone) and next-receiver modelling (xReceiver).

## 3. Does it reveal additional danger?

Evaluation uses five match-level folds. Each match is evaluated out of sample, with value maps also fitted without the evaluation matches. Incremental AUC is assessed using possession-weighted scoring and match-bootstrap 95% confidence intervals.

![Calibration and incremental predictive value on held-out matches](docs/validation/evidence.png)

*Figure 2. Probability calibration and improvements in five-second danger prediction over simpler baselines.*

- **Receiver prediction:** 48.6% top-one accuracy versus 11.0% chance; 81.7% top-three accuracy.
- **Next action:** log loss of 0.748 versus 0.889 using location alone.
- **Carry prediction:** forward and sideways R² of 0.91 and 0.90, versus 0.69 and 0.63 for constant velocity.
- **Five-second danger:** AUC of 0.930 and calibration error of 0.002.

The key result is incremental value. ENT adds **0.010 AUC (95% CI: 0.008 to 0.012)** beyond ball position, ball xT and teammate xT. Its recent trend adds a further 0.002 to 0.003.

On frames more than one second before the player possession ends, ENT adds **0.008 AUC (95% CI: 0.006 to 0.011)** beyond both SkillCorner possession-start values and already-peaked passing options. This is not a like-for-like comparison: ENT updates continuously; possession values are fixed at possession start; passing options are anchored to the pass actually played and explain it afterwards rather than forecasting it.

## 4. Practical implications and limitations

Rising ENT could shortlist sequences for defensive video review, identify contributing receivers or carries, and highlight changes in pressure, marking or compactness before a chance. ENT measures attacking threat from the observed game state, not individual defensive responsibility or the causal effect of a defensive decision.

Removing extrapolated player positions reduces danger AUC to 0.926 and incremental AUC to 0.0073. Tracking noise reduces performance. High danger probabilities and receiver probabilities between 0.4 and 0.8 are slightly overconfident.

Validation covers one league and 20 matches. Pass valuation assumes arrival; longer dribbles are treated as successive one-second carries. Loss has zero value, excluding opposition counter-threat. Engine features use no future frames, but annotated possession and extrapolated positions may rely on post-match processing. Live use requires a live tracking feed and causal possession segmentation; no live broadcast system has been validated. See [robustness](docs/ROBUSTNESS.md) and [live-readiness](docs/LIVE.md).

## 5. Reproduce and build on the work

Python 3.10+ and Git are required. In a clean environment:

```bash
git clone https://github.com/varunrout/expected-next-threat.git
cd expected-next-threat
python -m venv .venv
# Activate: source .venv/bin/activate (macOS/Linux)
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

**Quick check** (approximately 15 seconds with data cached; first download may take longer):

```bash
pytest -m "not slow"
```

**Full reproduction** (approximately 15 minutes and 8 GB RAM on the tested setup; allow extra memory and time on other machines):

```bash
python -m expected_next_threat.validate
```

This writes the numerical evidence and figure. Data downloads and caches automatically from SkillCorner at pinned commit `4340d27`. Retrain with `python scripts/train.py`.

Run the pretrained engine:

```python
from expected_next_threat import NextThreatEngine, load_match

engine = NextThreatEngine.pretrained()
match = load_match(1996435)
frames = engine.predict_match(match)
engine.plot_frame(match, frames, clock="75:50")
```

The pretrained demo uses all 20 matches; use the validation command for held-out results. See [the example notebook](notebooks/demo.ipynb).

ENT is an installable Python package under the [MIT licence](LICENSE.md). Its modular design supports new leagues, pass-completion modelling, defensive interpretation and integration with other open-source football analytics tools.

**Data:** [SkillCorner open data](https://github.com/SkillCorner/opendata). **Author:** Varun Rout.
