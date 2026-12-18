# Legal quick-reference (from MANUAL Appendix C)

| Action | Any jurisdiction? | Notes |
|--------|-------------------|-------|
| Analyze a ROM you own | Generally legal (personal study) | Check local law |
| Train a model on a commercial ROM | Unsettled | Do not ship weights |
| Train a model on homebrew/CC0 | Legal (permission) | Ship freely |
| Ship a model trained on commercial ROMs | Infringing | Do not do this |
| Ship a game that resembles a commercial game | Depends | Character likeness, trade dress, expression |
| Ship a game with CC0 assets and your own code | Legal | Conductor’s default |
| Ship a game with sprites extracted from a commercial ROM | Infringing | Never |

**Rule:** if the corpus source has `ship_weights: false`, Conductor refuses to ship any game whose models used that source unless `--accept-legal-risk` is passed.
