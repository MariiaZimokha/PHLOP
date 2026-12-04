# Question List - Grouped by Topic

This document lists all questions generated from `phlop/advanced_physics_questions.py` and `phlop/question_answer.py`, organized by topic/category.

---

## 1. Counting

### Object Count
- **Question**: "How many distinct physical objects appear in the video?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Numerical
- **Difficulty**: Easy
- **Question Type**: `object_count`

---

## 2. Motion Analysis

### Rolling Motion Detection
- **Question**: "How many objects exhibit rolling motion at any point?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Numerical
- **Difficulty**: Easy
- **Question Type**: `rolling_detection`

### Stopped Objects Count
- **Question**: "How many objects come to a complete stop during the video that we can see?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Numerical
- **Difficulty**: Easy
- **Question Type**: `stopped_objects_count`

### Stationary Duration
- **Question**: "How many seconds did the {object} spend stationary?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `stationary_duration`

### Stationary Start Time
- **Question**: "At what time in the video does the {object} first become stationary?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `stationary_start_time`

---

## 3. Collision Detection

### Collision Presence
- **Question**: "Are there any collisions between objects in the video?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Yes/No
- **Difficulty**: Easy
- **Question Type**: `collision_presence`

---

## 4. Collision Physics

### Momentum Conservation
- **Question**: "During the collision at t={time}s, the momentum ratio is {ratio}. What does this indicate?"
- **Source**: `question_answer.py` → `_collision_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Hard
- **Question Type**: `momentum_conservation`
- **Validity**: High leak — ratio is in the stem (see Validity Flags).

---

## 5. Collision Geometry

### Relative Velocity Magnitude
- **Question**: "At t={time}s, what was the relative velocity magnitude between {object1} and {object2} just before collision?"
- **Source**: `advanced_physics_questions.py` → `generate_collision_geometry_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `relative_velocity_magnitude`
- **Category**: Collision Geometry

### Relative Velocity Decision (30% of cases)
- **Question**: "At t={time}s, was the relative velocity between {object1} and {object2} high enough (above 1.5 m/s) to cause a highly inelastic collision?"
- **Source**: `advanced_physics_questions.py` → `generate_collision_geometry_questions()`
- **Type**: Multiple Choice (Decision Question)
- **Difficulty**: Medium
- **Question Type**: `relative_velocity_decision`
- **Category**: Collision Geometry
- **Note**: 30% of relative velocity questions are converted to decision questions with threshold reasoning

---

## 6. Post-Collision Motion

### Direction Reversal
- **Question**: "At t={time}s, after the collision, did {object} reverse its direction of motion?"
- **Source**: `advanced_physics_questions.py` → `generate_post_collision_motion_questions()`
- **Type**: Yes/No
- **Difficulty**: Medium
- **Question Type**: `direction_reversal`
- **Category**: Post-Collision Motion

---

## 7. Mass & Density

### Mass Ratio
- **Question**: "What is the mass ratio between {heaviest_object} (heaviest) and {lightest_object} (lightest)?"
- **Source**: `advanced_physics_questions.py` → `generate_mass_effects_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `mass_ratio`
- **Category**: Mass & Density

---

## 8. Material Properties / Physical Properties

### Friction Coefficient Comparison (Advanced)
- **Question**: "Between {object1} and {object2}, which has a higher friction coefficient, and by approximately how much?"
- **Source**: `advanced_physics_questions.py` → `generate_friction_coefficient_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `friction_coefficient_comparison`
- **Category**: Material Properties

### Highest Friction Coefficient (Basic)
- **Question**: "Which object had the highest friction coefficient?"
- **Source**: `question_answer.py` → `get_questions_answers()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `friction_comparison`
- **Category**: Physical Properties

---

## 9. Geometry & Shape

### Shape Distribution
- **Question**: "What is the distribution of object shapes in the simulation?"
- **Source**: `advanced_physics_questions.py` → `generate_shape_distribution_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Easy
- **Question Type**: `shape_distribution`
- **Category**: Geometry & Shape

---

## 10. Comparative Questions

### Fastest Object (Peak Velocity)
- **Question**: "Which object reached the highest peak velocity during the simulation?"
- **Source**: `advanced_physics_questions.py` → `generate_velocity_comparison_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `fastest_object`
- **Category**: Comparative Questions

---

## 11. Counterfactual Reasoning

### Velocity Scaling (Quadratic Relationship)
- **Question**: "At t={time}s, {object} has velocity {speed} m/s. If the initial velocity doubled, how much farther would it slide (assuming same friction)?"
- **Source**: `advanced_physics_questions.py` → `generate_velocity_scaling_counterfactual_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Hard
- **Question Type**: `velocity_scaling`
- **Category**: Counterfactual Reasoning

### Friction Scaling
- **Question**: "A {object} slides for {duration}s before stopping. If the friction coefficient were doubled, what would most likely happen?"
- **Source**: `advanced_physics_questions.py` → `generate_counterfactual_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Hard
- **Question Type**: `friction_scaling`
- **Category**: Counterfactual Reasoning

---

## 12. Property Competition

### Property Competition (Mass vs Friction)
- **Question**: "After colliding, {object1} (mass: {mass1} kg, friction: {friction1}) traveled farther than {object2} (mass: {mass2} kg, friction: {friction2}), despite being lighter/having higher friction. Why did this happen?"
- **Source**: `advanced_physics_questions.py` → `generate_property_competition_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Very Hard
- **Question Type**: `property_competition`
- **Category**: Property Competition
- **Note**: Tests understanding of how conflicting properties (mass, friction) interact to determine outcomes
- **Validity**: High leak — numeric mass/friction in the stem (see Validity Flags).

---

## 13. Conceptual Physics

### Newton's Second Law
- **Question**: "According to Newton's Second Law (F = m*a), if an object's mass doubles but the applied force remains the same, what happens to its acceleration?"
- **Source**: `advanced_physics_questions.py` → `generate_physics_principle_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `newtons_second_law`
- **Category**: Conceptual Physics
- **Validity**: Video-free textbook item (see Validity Flags).

### Stationary but Rotating (Apparent Contradiction)
- **Question**: "At t={time}s, a {object} is stationary but rotating. Is this physically possible?"
- **Source**: `advanced_physics_questions.py` → `generate_contradictory_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `apparent_contradiction`
- **Category**: Conceptual Physics

### Rolling with Slipping (Apparent Contradiction)
- **Question**: "At t={time}s, a {object} is both rolling and sliding. Can an object do both at the same time?"
- **Source**: `advanced_physics_questions.py` → `generate_contradictory_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `apparent_contradiction`
- **Category**: Conceptual Physics

### Temporal Consistency (Stationary → Accelerating)
- **Question**: "At t={time1}s, {object} is labeled as 'Stationary'. At t={time2}s, it is labeled as 'Accelerating'. Is this transition consistent?"
- **Source**: `advanced_physics_questions.py` → `generate_contradictory_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Hard
- **Question Type**: `temporal_consistency`
- **Category**: Conceptual Physics
- **Note**: For val/test splits, uses velocity inference instead of labels (split-aware masking)

### Label vs Observation Mismatch
- **Question**: "At t={time}s, {object} is labeled as 'Accelerating', but its velocity magnitude decreased from {prev_speed} m/s to {curr_speed} m/s. Is this possible?"
- **Source**: `advanced_physics_questions.py` → `generate_contradictory_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Hard
- **Question Type**: `label_observation_mismatch`
- **Category**: Conceptual Physics
- **Note**: Tests understanding that acceleration is a vector; speed can decrease while accelerating

---

## 14. Temporal Reasoning

### Event Sequence
- **Question**: "What is the correct chronological order of the following events: {event1}, {event2}, ..."
- **Source**: `advanced_physics_questions.py` → `generate_temporal_sequence_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Medium
- **Question Type**: `event_sequence`
- **Category**: Temporal Reasoning

---

## 15. Causal Reasoning

### Energy Analysis (Collision Type)
- **Question**: "At t={time}s, {object1} collides with {object2}. The collision is classified as '{collision_type}'. What does this imply about the system's energy?"
- **Source**: `advanced_physics_questions.py` → `generate_causal_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Hard
- **Question Type**: `energy_analysis_taxonomy`
- **Category**: Causal Reasoning
- **Note**: Currently uses taxonomy labels directly. Split-aware masking (inferring collision type from energy loss for val/test splits) is not yet implemented.

---

## 16. Multi-Hop Reasoning

### Indirect Causation (3-hop chain: A → B → C)
- **Question**: "{object1} hits {object2}. Later, {object2} hits {object3}. Is {object1} indirectly responsible for the second collision?"
- **Source**: `advanced_physics_questions.py` → `generate_multihop_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Very Hard
- **Question Type**: `indirect_causation`
- **Category**: Multi-Hop Reasoning

### Four-Hop Causation (A → B → C → D)
- **Question**: "{object1} hits {object2}. Then {object2} hits {object3}. Finally, {object3} hits {object4}. Is {object1} indirectly responsible for the collision between {object3} and {object4}?"
- **Source**: `advanced_physics_questions.py` → `generate_multihop_questions()`
- **Type**: Multiple Choice
- **Difficulty**: Very Hard
- **Question Type**: `four_hop_causation`
- **Category**: Multi-Hop Reasoning
- **Note**: System first attempts to find 4-hop chains, falls back to 3-hop if not found

---

## Validity Flags (Threats to Validity)

> Documentation of **current** generator behavior as reflected in the published paper metrics. No generator changes are applied here that would require regenerating QA or re-running evals. These flags support honest paper framing (Threats to Validity), not a new benchmark build.

The following question types can be answered with little or no visual dynamics, or overstate “counterfactual” depth. The paper should not claim that high accuracy on these types proves grounded visual physical reasoning.

**Now measured empirically** by the no-video (Cond-T) ablation: the same fine-tuned checkpoints are re-run on the same `test` questions with the video replaced by blank frames. `Cond-T` below is the text-only accuracy of the fine-tuned (`full`, with-physics) model (blank video); high values mean the item is answerable without watching the scene. Numbers are from `notebooks/analyze_text_only.py` (excl. `unknown`). All three models are now included; InternVL3's earlier pass was discarded (adapter silently ran base weights) and re-run with a verified loader.

| Question type | A-priori issue | SmolVLM | InternVL3 | Qwen2-VL | Empirical verdict |
|---|---|---|---|---|---|
| `direction_reversal` | Sign/direction stated or trivial | 0.90 | 0.90 | 0.90 | **Leak (all 3)** |
| `collision_presence` | Often decidable from stem framing | 0.77 | 0.71 | 0.69 | **Leak (all 3)** |
| `friction_scaling` | Verbal what-if, not re-simulation | 0.16 | **1.00** | **1.00** | **Leak (InternVL3, Qwen)** |
| `velocity_scaling` | Verbal formula; speed often in stem | 0.00 | **1.00** | **0.95** | **Leak (InternVL3, Qwen)** |
| `momentum_conservation` | Ratio embedded in stem | 0.02 | 0.42 | **0.86** | **Leak (Qwen)** |
| `mass_ratio` | Masses stated in stem | 0.02 | **0.95** | **0.81** | **Leak (InternVL3, Qwen)** |
| `energy_analysis_taxonomy` | Leans on taxonomy labels | 0.07 | **1.00** | **0.79** | **Leak (InternVL3, Qwen)** |
| `apparent_contradiction` | Meta-reasoning over labels | 0.03 | **1.00** | **0.85** | **Leak (InternVL3, Qwen)** |
| `newtons_second_law` | Video-free textbook prompt | **0.69** | **1.00** | 0.38 | **Leak (SmolVLM, InternVL3)** |
| `four_hop_causation` | Chainable from stem entities | **0.93** | **1.00** | 0.48 | **Leak (SmolVLM, InternVL3)** |
| `indirect_causation` | Chainable from stem entities | 0.13 | **1.00** | **0.94** | **Leak (InternVL3, Qwen)** |
| `stationary_duration` | Duration sometimes stated | 0.54 | **1.00** | **0.79** | **Leak (all 3)** |
| `property_competition` | Mass/friction pasted into stem | 0.31 | **1.00** | 0.50 | **Leak (InternVL3)** (small n=36) |
| `temporal_consistency` | Meta-reasoning over labels | 0.00 | **1.00** | 0.57 | **Leak (InternVL3, Qwen)** |
| `friction_coefficient_comparison` | Comparative, values in stem | 0.00 | **0.98** | 0.55 | **Leak (InternVL3, Qwen)** |
| `relative_velocity_magnitude` | Requires visual tracking | 0.00 | 0.76 | 0.01 | Video-required for SmolVLM/Qwen; InternVL3 memorized |
| `relative_velocity_decision` | Requires visual tracking | 0.01 | 0.51 | 0.04 | Video-required for SmolVLM/Qwen; InternVL3 memorized |

Key takeaways: (1) leakage is **real, large, and worst for the best model** — InternVL3 (highest headline accuracy) recovers **86–93%** of its with-video score text-only (official basis, matching the paper's headline table; **84–92%** with the degenerate `unknown` bucket removed), hitting Cond-T = 1.00 on a dozen templates; Qwen2-VL recovers 73–78% (66–73% excl. `unknown`); SmolVLM 44–52% (36–45% excl. `unknown`); (2) leakage is **model-specific** — Qwen exploits numeric/formula stems, SmolVLM exploits textbook/causal-chain stems, InternVL3 memorizes almost everything; (3) the a-priori "high-leak" set (momentum/newtons/property_competition) is only *partly* confirmed and misses strong empirical leaks like `friction_scaling`, `velocity_scaling`, and `direction_reversal`; (4) physics hints raise text-only accuracy by **+13.8 pts** (InternVL3) and **+13.5 pts** (Qwen) — direct evidence of hint leakage; (5) purely perceptual templates correctly collapse to ≤4% without video for the models that use it (SmolVLM, Qwen), validating the ablation.

**Completed (Section: No-Video Ablation / Cond-T in the paper):**
1. ✅ Text-only (no-video) accuracy per question type — `notebooks/results_text_only/`, summarized by `analyze_text_only.py`.
2. ✅ Cond-V vs Cond-T overall and Δ, excl. `unknown` — Table `tab:cond_t` (all 3 models).
3. ✅ InternVL3 `full` Cond-T — re-run with verified LoRA loader; adapter confirmed applied.
4. ⏳ Answerable-only score excluding static-camera unanswerable items (~11%) — still recommended.

---

## Summary Statistics

### By Source File

**From `question_answer.py`:**
- Total question types: 8
- Categories: Counting, Motion Analysis, Collision Detection, Collision Physics, Physical Properties
- Questions: Object Count, Rolling Motion Detection, Stopped Objects Count, Stationary Duration, Stationary Start Time, Collision Presence, Momentum Conservation, Highest Friction Coefficient

**From `advanced_physics_questions.py`:**
- Total question types: 18
- Categories: Collision Geometry, Post-Collision Motion, Mass & Density, Material Properties, Geometry & Shape, Comparative Questions, Counterfactual Reasoning, Property Competition, Conceptual Physics, Temporal Reasoning, Causal Reasoning, Multi-Hop Reasoning
- Questions: Relative Velocity Magnitude, Relative Velocity Decision, Direction Reversal, Mass Ratio, Friction Coefficient Comparison, Shape Distribution, Fastest Object, Velocity Scaling, Friction Scaling, Property Competition, Newton's Second Law, Stationary but Rotating, Rolling with Slipping, Temporal Consistency, Label vs Observation Mismatch, Event Sequence, Energy Analysis (Taxonomy), Indirect Causation (3-hop), Four-Hop Causation

**Total**: 26 question types

### By Difficulty Level

- **Easy**: 5 question types
  - Object Count, Rolling Motion Detection, Stopped Objects Count, Collision Presence, Shape Distribution
- **Medium**: 13 question types
  - Stationary Duration, Stationary Start Time, Relative Velocity Magnitude, Relative Velocity Decision, Direction Reversal, Mass Ratio, Friction Coefficient Comparison (Advanced), Highest Friction Coefficient (Basic), Fastest Object, Newton's Second Law, Stationary but Rotating, Rolling with Slipping, Event Sequence
- **Hard**: 6 question types
  - Momentum Conservation, Velocity Scaling, Friction Scaling, Energy Analysis (Taxonomy), Temporal Consistency, Label vs Observation Mismatch
- **Very Hard**: 3 question types
  - Indirect Causation (3-hop), Four-Hop Causation, Property Competition

**Total**: 26 question types

### By Answer Type

- **Numerical**: 3 question types
  - Object Count, Rolling Motion Detection, Stopped Objects Count
- **Yes/No**: 2 question types
  - Collision Presence, Direction Reversal
- **Multiple Choice**: 21 question types
  - All remaining questions (including decision questions)

---

## Notes

1. Some questions use dynamic placeholders (e.g., `{object}`, `{time}`, `{speed}`) that are filled in at runtime based on simulation data.

2. Questions are generated conditionally based on:
   - Presence of specific events (collisions, motion types, etc.)
   - Number of objects in the simulation
   - Available physics data (velocities, masses, friction coefficients, etc.)

3. Both files include deduplication logic to avoid generating identical questions.

4. Questions are shuffled randomly before being returned.

5. **Split-Aware Label Masking**: For val/test splits, taxonomy labels are masked and questions require inference from raw velocity/position data. This ensures fair evaluation without ground truth hints. Currently implemented for `temporal_consistency` questions. Split-aware masking for energy analysis questions (inferring collision type from energy loss) is not yet implemented.

6. **Decision Questions**: 30% of relative velocity questions are converted to decision questions with threshold reasoning, improving reasoning depth.

7. **Threshold Matching**: Energy loss thresholds in `physics_engine.py` (used for collision classification):
   - Elastic: <10% loss (ke_ratio > 0.9)
   - Partially Inelastic: 10-50% loss (ke_ratio > 0.5)
   - Highly Inelastic: ≥50% loss (ke_ratio ≤ 0.5)
   - Note: These thresholds are used by the physics engine for taxonomy classification, but are not currently used for question generation with split-aware masking.

8. **Code Optimization**: The implementation uses caching for object descriptions, properties, and peak velocities to avoid repeated calculations.

9. **Question Generation Logic for Multiple Elements:**
   
   The system uses different strategies when multiple elements (objects, collisions, events) are available:
   
   **A. Single Comparison Question (Pick Extremes):**
   - **Friction Coefficient** (`generate_friction_coefficient_questions`): Collects all objects with friction, sorts them, picks the **highest and lowest**, generates **ONE** comparison question between them.
   - **Mass Ratio** (`generate_mass_effects_questions`): Collects all objects, sorts by mass, picks **heaviest and lightest**, generates **ONE** ratio question.
   - **Fastest Object** (`generate_velocity_comparison_questions`): Finds peak velocity for all objects, picks **fastest**, generates **ONE** question.
   - **Shape Distribution** (`generate_shape_distribution_questions`): Counts all shapes, generates **ONE** question about the overall distribution.
   
   **B. One Question Per Method (Early Return):**
   - **Collision Geometry** (`generate_collision_geometry_questions`): Loops through collisions, generates **ONE** question for the first valid collision, then **returns immediately** (line 191-192).
   - **Post-Collision Motion** (`generate_post_collision_motion_questions`): Loops through collisions, generates **ONE** question for the first valid collision, then **returns immediately** (line 254-255).
   - **Velocity Scaling** (`generate_velocity_scaling_counterfactual_questions`): Loops through objects, generates **ONE** question for the first object meeting criteria (speed > 1.0 and eventually stops), then **returns immediately** (line 525-526).
   
   **C. One Question Per Unique Collision:**
   - **Causal Questions** (`generate_causal_questions`): Uses a `seen_collisions` set to track processed collisions. For each **unique collision**, generates **ONE** energy analysis question based on collision type from taxonomy.
   - Each collision is only processed once (deduplicated by time and object pair).
   
   **D. One Question Per Object/Event (Multiple Possible):**
   - **Counterfactual Friction** (`generate_counterfactual_questions`): Loops through **all objects**, generates **one question per object** that has a sliding event (sliding → friction stop sequence).
   - **Contradictory Questions** (`generate_contradictory_questions`): Uses boolean flags to ensure only **one question per contradiction type** (e.g., one for "stationary but rotating", one for "rolling with slipping").
   
   **E. Limited to First N Collisions:**
   - **Momentum Conservation** (`question_answer.py` → `_collision_questions`): Processes only the **first 3 collisions** (`collisions[:3]`), generates one question per collision if momentum data is available.
   
   **F. All Objects as Options:**
   - **Highest Friction** (`question_answer.py`): Finds the object with maximum friction, but includes **ALL objects** as options in the multiple choice question (line 330).
   
   **G. Property Competition Questions:**
   - **Property Competition** (`generate_property_competition_questions`): Analyzes collisions to find scenarios where properties conflict (e.g., lighter object travels farther). Generates **ONE** question per qualifying collision scenario, then returns immediately.
   
   **Summary:**
   - Most comparison-based questions generate **ONE** question by selecting extremes (highest/lowest, fastest, etc.).
   - Event-based questions (collisions, motion) typically generate **ONE** question per method with early return.
   - Causal questions are the exception: they can generate **multiple questions per collision** (up to 3), but each collision is processed only once.
   - Counterfactual questions can generate **multiple questions** (one per object/event that meets criteria).
   - Property competition questions generate **ONE** question per qualifying collision scenario.
