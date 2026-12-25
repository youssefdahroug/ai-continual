# Catastrophic forgetting, measured task by task

Split MNIST into five tasks of two digits each - 0/1, 2/3, 4/5, 6/7, 8/9 - and train one small
network on them in sequence, the way a model meets data in the real world. The question is not how
accurate it is, but what learning task 5 does to task 1.

**Result: the naive network finishes at 19.7% average accuracy, and task 1 is at exactly 0.0%.** It
had 100% on task 1 right after learning it. Keeping 80 examples per class (800 images, 1.6% of the
training set) and replaying them brings the average back to **90.1%**, with task 1 at 93.9%. Training
on everything at once is the ceiling: 97.6%.

![demo](demo.png)

## Protocol

| piece | choice |
| --- | --- |
| model | MLP 784-256-256-10, ReLU, one head over all ten digits |
| tasks | 5, two digits each, in order 0/1, 2/3, 4/5, 6/7, 8/9 |
| training | 2 epochs per task, Adam, lr 1e-3, batch 64 |
| fitting data | 50,000 MNIST training images |
| selection | 10,000 held out from the training split, used to choose the replay size |
| reporting | the 10,000-image MNIST test set, scored once per configuration |

Architecture, learning rate and epochs were fixed before any run. The only thing chosen on the
validation split is how many examples per class to keep for replay (swept over 0, 10, 20, 40, 80).

## Replay sweep (validation split)

| examples per class | final average accuracy |
| --- | --- |
| 0 (naive) | 19.7% |
| 10 | 60.7% |
| 20 | 74.1% |
| 40 | 83.3% |
| **80** | **90.1%** |

## Test set, after all five tasks

| configuration | task 1 | task 2 | task 3 | task 4 | task 5 | average |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 0.0% | 0.0% | 0.0% | 0.0% | 98.3% | 19.7% |
| replay, 80/class | 93.9% | 89.8% | 79.2% | 90.2% | 97.5% | **90.1%** |
| joint training (all data) | 98.9% | 98.0% | 96.9% | 97.3% | 97.1% | 97.6% |

The full matrices are in `results.json`: each row is the accuracy on all five tasks after learning
one more task.

## What this shows

- Forgetting is not gradual, it is total. Each task is at 98-100% right after learning it and at 0%
  one step later. The network does not degrade, it gets overwritten.
- Average accuracy of 19.7% is exactly what "only the last task works" looks like on five equally
  sized tasks - a model that has learned nothing about the previous 80% of the problem.
- Replay works out of all proportion to its cost: 800 stored images, 1.6% of the training set, close
  most of the gap (90.1% against a 97.6% joint ceiling). Storing a handful of examples per class is
  the cheapest fix in the whole experiment.
- Task 3 is the weakest under replay (79.2%). The middle tasks in a sequence are the ones that get
  squeezed: they have the fewest stored examples relative to the tasks on either side.
- Caveats: MNIST with a small MLP, two epochs per task, one seed, and replay is the simplest
  continual-learning baseline. Regularisation methods (EWC and friends) are not tested here.

## Run it

```
pip install -r requirements.txt
./fetch_data.sh                  # or point NPZ in forget.py at a local mnist.npz
python forget.py select          # replay sweep on the validation split
python forget.py final           # test set, one scoring per configuration
python make_demo.py
```

## License

MIT
