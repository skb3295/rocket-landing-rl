# Rocket Landing with Reinforcement Learning

A simulated rocket that taught itself to land. It controls its own throttle and tilts its engine to steer, using a policy trained with reinforcement learning instead of hand-written control rules.

The rocket flies in [MuJoCo](https://mujoco.org/), a physics simulator, with full six-degree-of-freedom motion: it can move and rotate in every direction. The policy was trained with Proximal Policy Optimization (PPO).

![The rocket descending onto the landing pad](media/landing.gif)

Read the full write-up: [Precision Rocket Landing via Deep Reinforcement Learning](docs/rocket-landing-paper.pdf) (PDF)

![Height, vertical speed, and tilt during one landing](landing.png)

*A separate test landing by the trained policy. It brakes from over 5 m/s to under 1 m/s and corrects a 4.6° starting tilt.*

## Results

Each test is 100 simulated landings. The rocket starts tilted up to 5° and falling at 2 m/s.

| Start height | Max start offset (each direction) | Policy 09 | Policy 05 |
| --- | --- | --- | --- |
| 12 m | 1 m | **100 of 100** | 99 of 100 |
| 20 m | 1 m | 0 of 100 | 98 of 100 |
| 12 m | 3 m | 70 of 100 | 68 of 100 |

A landing counts only if the rocket:

- touches down below 2 m/s vertically and 3 m/s overall
- is tilted less than 3° at touchdown
- lands on the pad, which has a 4 m radius
- is still upright 3 seconds later

Our paper reports 95 of 100 landings. The table comes from a separate test written later, `landing_test.py`, which anyone can rerun with the policies in this repo.

**What the policies don't do well:** they land softly and upright, but they don't steer to the center of the pad. From 12 m, policy 09 typically lands about 2.3 m from the center. That is why it misses more often when it starts farther away.

## Why reinforcement learning?

Rocket landings are usually guided by optimization, which calculates a fuel-efficient path using a model of the vehicle. Reinforcement learning takes a different route: the policy practices in simulation until it learns what works, and then it only needs a quick calculation at each step. The tradeoff is that its behavior is harder to guarantee, as the 20 m results show.

## How it works

| Part | Details |
| --- | --- |
| What the policy sees | Position, velocity, orientation (as a quaternion), and rotation rate |
| What it controls | Throttle, plus engine tilt in two directions |
| What it's rewarded for | Staying over the pad, slowing down, staying upright, using little control effort, and touching down gently |
| The rocket | 3 m tall body, 320 kg, with up to 6,000 N of thrust |

![The engine tilting to steer](media/engine-gimbal.gif)

*The engine tilts to push the rocket sideways or turn it upright.*

The simulation leaves out wind, air resistance, and the weight lost as fuel burns. The engine also responds instantly.

## Training

![Average reward per episode over about 7 million training steps](media/training-reward.png)

*The reward stays near zero for about 1.5 million steps, then climbs as the policy learns to brake and stay upright. It dips twice along the way.*

## More landings

These clips show repeated landings from several camera angles. The simulation resets right after each touchdown.

[Clip 1](media/landings-1.mp4) · [Clip 2](media/landings-2.mp4) · [Clip 3](media/landings-3.mp4) · [Clip 4](media/landings-4.mp4) · [Clip 5](media/landings-5.mp4)

## Run it

Python 3.10 or newer is required. Run everything from the main project folder.

```bash
pip install -r requirements.txt

python src/landing_test.py                                      # 100 landings from 12 m
python src/landing_test.py --height 20 --model landing_pre_05_vertical
python src/landing_test.py --plot landing.png                   # also plot the first landing
```

To train a new policy:

```bash
python src/train.py
```

The trained policies here were built up over several training runs with different settings, so one run of `train.py` won't reproduce them exactly. The current environment also starts the rocket just above the ground. To train on a full descent, raise `start_altitude` in `src/rocket_env.py`.

The "Success rate" printed during training counts every moment spent near the ground, not completed landings. Use `landing_test.py` for real results.

## Files

| File | Purpose |
| --- | --- |
| `src/rocket.xml` | The rocket, landing pad, and engine |
| `src/rocket_env.py` | The training environment and reward |
| `src/train.py` | PPO training |
| `src/landing_test.py` | Landing test and plot |
| `models/` | Two trained policies and their input scaling |
| `docs/` | The project paper |
| `media/` | Animations, video clips, and the training chart |

## Next steps

- Reward the policy more for landing near the center of the pad
- Train from a wider range of heights and starting positions
- Add wind, air resistance, and fuel use
- Compare it with an optimization-based controller

## Team

Built by Samarth Bhatt and Nick Kaefer as a project for Dr. Tan Bui-Thanh's COE 379L - Introduction to Machine Learning / Data Science class.

AI was not used in the writing of any code. AI was used to structure the ReadME, organize files in the repository, and implement graphs & data collection.
