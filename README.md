# Hinger with Sign Language

Play the board game Hinger against an AI by showing hand signs to your camera. The program recognises the American Sign Language (ASL) letters A–Z and turns each letter into a move.

![The game window: the player's sign is read as A and waits to be confirmed](figures/game_window.png)

## Highlights

- **AI player:** minimax and alpha-beta search with iterative deepening, limited to 1.5 seconds per move
- **Sign recognition:** 94.7% accuracy on 207 test photos, using MediaPipe hand landmarks and an SVM
- **Our own dataset:** 1,040 hand photos, taken by the four team members
- **k-NN from scratch:** compared with a Decision Tree and an SVM from scikit-learn
- **Three ways to play:** a window, hand signs in the terminal, or the keyboard

## The game

Hinger is played on a 5 × 5 board whose cells are named A to Y. Players take turns removing one counter.

- Each move costs one point for every neighbouring cell that still has counters.
- A **hinger** is a cell with one counter whose removal splits a group of cells apart. Playing one earns 100 points.
- Both players start with 100 points. When the board is empty, the higher score wins.
- An illegal move, or Z (give up), loses the game.

## Setup

You need Python 3.12. Run all commands from the project folder.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Play

```bash
python -m hinger.game.gui             # in a window, with hand signs
python -m hinger.game.sign_game       # in the terminal, with hand signs
python -m hinger.game.keyboard_game   # in the terminal, with the keyboard
```

For the camera, keep your whole right hand and wrist in the square, then press Enter to take the photo or Esc to cancel. You confirm each letter before it is played. Without a camera, use a photo from `data/demo/`.

On a Mac, run it from Terminal and allow camera access in System Settings.

## How sign recognition works

```mermaid
flowchart LR
    A[Hand photo] --> B[MediaPipe<br>21 hand points]
    B --> C[Normalise<br>position and size]
    C --> D[60 numbers]
    D --> E[SVM]
    E --> F[Letter = move]
```

Each hand is moved so that the wrist is at zero and scaled by the length of the palm, so its position and size in the photo do not matter. Rotation is kept, because some letters differ mainly by direction.

## Results

All models used the same 828 training and 207 test samples, and were tuned with 5-fold cross-validation.

| Model | Cross-validation | Test accuracy |
|---|---|---|
| k-NN (from scratch) | 87.9% | 91.8% |
| Decision Tree | 83.9% | 81.2% |
| **SVM (used in the game)** | **94.1%** | **94.7%** |

Reducing the 60 features to 8 with PCA lowered the accuracy of every model. The [confusion matrix](figures/confusion_svm.png) shows which letters the SVM mixes up.

## Tests and training

```bash
pytest                              # run the tests
python -m hinger.models.train       # repeat the training; results go to outputs/
```

To rebuild the data from photos, put them in `data/images/<letter>/`, then run `extract_landmarks`, `clean_data` and `preprocess` in that order, each with `python -m hinger.vision.<name>`. The full photo set is not included, for privacy.

## Project structure

```text
src/hinger/
  game/       Board, AI player, and the three versions of the game
  vision/     From photo to letter: landmarks, cleaning, features
  models/     k-NN, PCA, training and tuning
models/       The trained SVM and MediaPipe's hand model
data/         Landmark data and five demo photos
figures/      Charts
tests/        Automated tests
```

## Limitations

- The training photos show only four people's right hands on plain backgrounds, so accuracy will be lower for other people and settings.
- The same four people appear in the training and test photos, so 94.7% does not measure accuracy on a new person.
- J and Z are moving signs in ASL. Here they are recognised from a still pose.
- Similar letters are sometimes confused, such as P with G or H, and K with V.
