# Results

Measured on the published model, against the target photo at 1408 × 1408.

## Color match

Average color difference by area (dE, lower is better; around 2 is hard to see).

| Area | First version | Published |
|---|---|---|
| Forehead | 3.4 | 3.4 |
| Eyes | 1.5 | 1.4 |
| Nose | 0.8 | 0.9 |
| Left cheek | 1.3 | 1.3 |
| Right cheek | 2.5 | 2.2 |
| Lips | 1.3 | 1.3 |
| Chin | 3.1 | 2.8 |
| Neck | 3.4 | 2.7 |
| Chest | 1.3 | 1.2 |
| Hair, top | 5.9 | 6.6 |
| Hair, lower | 7.0 | 6.5 |

The rebuild barely moves these numbers, because they only see the front. Its gain is from every other angle: [before and now](images/rebuild_before_now.jpg).

The outline is off by a median of 2 pixels and a mean of 3.3, measured on the rebuilt copy described below.

## Splat

| | |
|---|---|
| Splats after training | 648,417 |
| Training | 15,000 steps, 10 minutes on one Radeon AI PRO R9700 |
| Views never trained on, whole picture | 32.2 dB |
| Views never trained on, face | 31.6 dB |
| Trained views, whole picture | 33.0 dB |

The small gap between trained and untrained views means it learned the shape and did not memorize the pictures.

## Does it rebuild?

Yes. The whole pipeline was run in an empty copy of this repo, starting from only the two files in `refs/`. The result looks the same and scores the same to within 0.2 dE, with 32.2 dB on untrained views. It is not identical down to the last splat.

Time on a 32-thread desktop, with two R9700 cards rendering and one training:

| Step | Time |
|---|---|
| `head` | 3 min |
| `light` | 3 min |
| `skin` | 1 min |
| `body` | 10 s |
| `hair` | 2.5 min |
| `paint` | 1.5 min |
| `views` | 10.5 min |
| `splat` | 10 min |

Add the first-time downloads and the container build.

## Known flaws

- The back hair is smoother and plainer than the front, with a slightly dark, uneven patch near the ends.
- A raised ridge shows where the front locks meet the crown.
- Small shiny spots on the shirt near her right armpit, and on the crown.
- The locks on the right side of the picture are wispier than in the photo.
- The forehead looks slightly orange from 45°.
- The arms stop above the elbow.
- The splat has one fixed light and one color per splat, so shine does not move as you turn her. The path-traced model does not have this limit.
