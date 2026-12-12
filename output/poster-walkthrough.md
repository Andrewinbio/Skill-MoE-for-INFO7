# INFO 762 poster walkthrough

## About 90 seconds

1. **Question.** Skill-MoE routes a question to several expert responses, then asks a separate model call to synthesize them. On MedMCQA, we asked whether the experts' agreement tells us when that synthesis is worth doing.
2. **Method.** We built skill profiles for three checkpoints using 504 training questions and drew three responses per question. We fit logistic models on 2,507 questions for two events: the aggregator gets the answer wrong, and the aggregator corrects an incorrect vote. We compared router confidence, answer disagreement and entropy, and their combination.
3. **Prediction.** On the 840 held-out questions, combining those signals raised helpfulness average precision from 0.060 with router confidence to 0.263. Helpfulness was rare, at 38 of 840 questions. Disagreement supplied much of the predictive signal.
4. **Decision.** We picked a threshold on 831 validation questions to maximize skipped calls within two accuracy points of always aggregating. With that threshold fixed, held-out replay used seven aggregator calls and got 64.17% correct. Always aggregating used 840 calls and got 64.64% correct. Always voting got 63.81% correct, so it also met the tolerance on this split.
5. **Qualification.** The interval crosses the two-point loss boundary. Four pairs shared stems and choices across splits. Excluding the affected held-out item left the loss at 0.48 points. Every replay still pays for the expert draws.

## Likely questions

**What does router confidence measure?**  
It is the maximum probability in the normalized, skill-profile-derived routing distribution. It measures how heavily the router favors one expert. The logistic models estimate probabilities for the specific outcomes from fit data, and the held-out reliability plot compares predicted probabilities with observed rates within bins.

**Why report average precision and AUROC?**  
AUROC describes ranking across positives and negatives. Average precision highlights performance on the rare helpful cases. Disagreement alone had slightly higher helpfulness AUROC than the combined model (0.819 versus 0.817). The combined model had considerably higher average precision (0.263 versus 0.160). Brier score measures probability error, with smaller values better.

**Does disagreement always make an aggregator call worthwhile?**  
Disagreeing votes accounted for 35 of the 38 helpful outcomes and all 31 harmful outcomes. The subgroup is where the aggregator most often changes correctness in either direction. The net improvement from always aggregating was four extra correct answers among the 359 disagreeing questions.

**What happens when a model is selected more than once?**  
A routed slot is a draw, so the same checkpoint can contribute different sampled answers. This happened on 751 of 840 held-out questions. The primary vote uses every draw and resolves ties by the earliest valid draw. The sensitivity analysis retains the first draw from each checkpoint and compares its vote against the same saved aggregator output. Under that analysis the frozen sensitivity policy used 97 calls and lost 2.38 points.

**How do we know the threshold was chosen fairly?**  
Fit data trained the models. Validation selected the thresholds and the code saved them in an artifact that records the input and code hashes before held-out correctness was scored. Missing votes or scores forced aggregation. The empirical tolerance was assessed against always aggregating on the same questions.

**How did overlap change the result?**

Three pairs with the same stem and choices crossed from fit to validation. One had conflicting gold keys, which we retained as recorded. A fourth pair linked validation and held-out. Removing the affected held-out item gave 538/839 correct versus 542/839 for always aggregating. Removing all three held-out items with previously seen stems gave 536/837 versus 540/837. Both checks kept the original model and threshold and used seven calls. Other paraphrases could remain.

**Why use a calibrated policy if a vote alone worked?**  
Always voting lost 2.17 points on validation and failed the preselected constraint there. Held-out voting lost only 0.83 points. The frozen policy recovered three correct answers relative to voting on the held-out set and used seven calls. The observed advantage is small, and the held-out set provides no basis to reselect the threshold.

**Does 99.17% fewer calls mean 99.17% faster inference?**  
All policies still generated 337,826 held-out expert output tokens in the original collection. Always aggregating generated 114,263 additional output tokens. Across the full collection, timed expert and aggregator generation took 1,198.45 and 504.57 seconds respectively. A live deployment would be needed to measure the latency effect of bypassing.

**What did Andrew contribute?**  
Andrew DePass adapted Skill-MoE for Cheaha, executed the pilots and routed collection, and implemented and ran the scoring, probability models, policy selection, and held-out analysis.
