# What is missing from synthetic night?

**Team 26, SessionFusion**  
[Qisheng Zhou](https://github.com/Jaasssoooonnnnn) and [Baosheng Jin](https://github.com/Eric-Jinbaosheng), NYU Computer Vision, Fall 2026

Can a model trained with night views generated from daytime photos recognize a location after dark? We studied five Oxford Day-and-Night sites using MegaLoc. We measured how easily the model matched each type of query and how each type of training data affected retrieval at a new site.

## Project history

The team began work on November 2, 2026. After the original Git history was lost, Baosheng Jin imported the surviving files on December 21, 2026. The [project timeline](#project-timeline) lists the author the team identified for each batch.

## Project timeline

The team recalls alternating every two days, starting with Qisheng Zhou. The dates below follow that schedule. Both Git timestamps use noon Eastern on each listed date because the original times and exact changes were lost. Baosheng Jin imported all 20 batches on December 21, 2026.

| Batch | Recalled date | Author | Topic |
| ---: | --- | --- | --- |
| 01 | 2026-11-02 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Recover the research proposal and project scope |
| 02 | 2026-11-04 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Load Oxford image lists and camera poses |
| 03 | 2026-11-06 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Pair night queries with nearby daytime views |
| 04 | 2026-11-08 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Include the MegaLoc model used for retrieval |
| 05 | 2026-11-10 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Model exposure, sensor noise and motion blur |
| 06 | 2026-11-12 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Extract descriptors and rank daytime images |
| 07 | 2026-11-14 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Summarize retrieval conditions across sites |
| 08 | 2026-11-16 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Evaluate matched queries against a shared gallery |
| 09 | 2026-11-18 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Check positive ranks and gallery exclusions |
| 10 | 2026-11-20 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Compare imaging effects and viewpoint groups |
| 11 | 2026-11-22 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Prepare repeatable noise and blur perturbations |
| 12 | 2026-11-24 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Evaluate image strength settings with MegaLoc |
| 13 | 2026-11-26 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Aggregate strength sweeps and paired intervals |
| 14 | 2026-11-28 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Summarize held-out sites and training seeds |
| 15 | 2026-11-30 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Select representative successes and failures |
| 16 | 2026-12-02 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Compare fine-tuning runs and the matched Aria subset |
| 17 | 2026-12-04 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Audit source coverage and calibrated camera settings |
| 18 | 2026-12-06 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Import Oxford evaluation tables, plots and case studies |
| 19 | 2026-12-08 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Recover the Qwen image-editing client |
