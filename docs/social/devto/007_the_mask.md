The headline said 62.47%. Then we decoded the text and looked at it. Short golds are padded with filler; the loss mask had marked all of it as content. Filler region: 99.1% accuracy. Real content: 37.4%. Half the exam was free points.

![The Mask](https://raw.githubusercontent.com/hr1juldey/Chintak/main/docs/social/thumbs/007_mask.jpg)

This is post 7 of 7, the last in the series. [30-second narrated video](https://github.com/hr1juldey/Chintak/blob/main/docs/social/videos/007_mask.mp4). The most consequential discovery of the campaign came from the boring thing: decode the text and look.

## Decode before you theorize

My collaborator asked to see the writing decoded. Five of eight dying rollouts are pure whitespace. The two longest survivors write generic import blocks, plausible and wrong. And decoding the GOLD exposed the deeper fault: short-gold episodes pad to four windows with EOS-window codes, the loss mask marked all 800 positions as content, and the filler region trains to 99.1 percent accuracy while real content runs 37.4 percent. Thirty-nine of 64 validation episodes are about half filler.

The 62.47 headline was approximately 37 real plus free points.

## What a lying instrument costs

Every score before that day carries the inflation; within-run comparisons survive, absolutes do not. Two days of training decisions had been read through a number that included free points — and the free points were invisible precisely because the metric moved in the right direction for the right-sounding reasons.

The mask fix is committed: an explicit content-length function marks only real content in the loss, permanently, by default. The instrument that lied is retired.

## Audit the mask before trusting the metric

A loss mask that marks filler as content turns half the exam into free points and launders the headline. This is not a Chintak-specific bug. Any fixed-length target with tail padding — machine translation with pad tokens, audio codecs with silence, code windows with EOS filler — has the same failure mode, and the fix is the same boring move: decode the target, look at what the mask calls content, and check it against the real thing.

## The series in one paragraph

A copier that scored 99.96 by transcription. A blind run that scored zero with healthy curves. A pipeline that ate 454 GB to produce 163 MB. A recovery path that restarted from zero twice. A conditional metric that climbed to 62.47 while free writing sat at 8. A divergence ledger that put 58 of 64 deaths at the first code. And a loss mask that had been grading padding as content. None of these were found by cleverness; every one was found by a measurement that was allowed to fail — a free-decode probe, a wall of zeros read correctly, a disk counter, a resume smoke test, an honest ruler, a ledger, a decode-and-look.

The next run is in flight as I write this, with the honest mask and the door explicitly taught, kill gates armed. The result gets reported whatever it is. Receipts, failure ledger, chronicles, and every number above: [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak).

That's the series. The repo is the receipts.
