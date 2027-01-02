# VeriFrame

**Seven agents check whether a video is real, AI-generated, face-swapped or altered, and show you why.**

[Website](https://veri-frame.vercel.app) | [How it works](#how-it-works) | [The model I trained](#the-model-i-trained) | [Results](#results) | [Run it yourself](#run-it-yourself)

![Python](https://img.shields.io/badge/Python-FastAPI-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)
![PyTorch](https://img.shields.io/badge/Training-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/Inference-ONNX%20INT8-005CED?logo=onnx&logoColor=white)
![React](https://img.shields.io/badge/Website-React%20%2B%20three.js-087EA4?logo=react&logoColor=white)

![The VeriFrame home page](docs/images/home.png)

| 0.93 AUC | 211 of 251 | 1,579 clips | 23 MB |
|:---:|:---:|:---:|:---:|
| whole team, on 86 test videos | test videos right, my model alone | used to train and validate it | model size, down from 87 MB |

## One check from start to end

![The agents working on a video, ending with the report](docs/images/team.gif)

This is a recorded run, sped up about 4 times. It took 46 seconds. The AI-generation specialist first believed the clip was real. My own model disagreed, so the skeptic sent the specialist back, a different Gemini model took the second look, and the verdict was AI-generated with 91 out of 100.

## How it works

```mermaid
flowchart LR
    V([Video]) --> L[Lead investigator]
    L --> G[AI-generation specialist]
    L --> F[Face specialist]
    L --> M[Motion specialist]
    L --> S[Source and sound]
    G --> K[Skeptic]
    F --> K
    M --> K
    S --> K
    K -. one second look .-> R[Specialist again]
    R --> J[Judge]
    K --> J
    J --> O([Report])

    classDef lead fill:#f4efe7,stroke:#8a857c,color:#14171a
    classDef gen fill:#ffb347,stroke:#b87a1f,color:#14171a
    classDef face fill:#ff7a8a,stroke:#b84a58,color:#14171a
    classDef motion fill:#5cc4ff,stroke:#2b86b8,color:#14171a
    classDef source fill:#7fe0a0,stroke:#3f9a5e,color:#14171a
    classDef skeptic fill:#b9a2ff,stroke:#7a62c4,color:#14171a
    classDef judge fill:#e8c98a,stroke:#a88a4c,color:#14171a
    class L lead
    class G,R gen
    class F face
    class M motion
    class S source
    class K skeptic
    class J judge
```

| Agent | What it does | Runs on |
|---|---|---|
| Lead investigator | Looks at the video first and writes questions for the specialists | Gemini |
| AI-generation specialist | Watches the clip with sound and looks for signs of a video generator | Gemini and my model |
| Face specialist | Looks for swapped faces: seams, wrong light, features that slide | Gemini and a face-swap model |
| Motion specialist | Checks if things move the way they would in reality | Gemini and OpenCV |
| Source and sound | Reads the signed C2PA label and checks the sound | Fixed rules |
| Skeptic | Tries to prove the others wrong and can send one of them back | Gemini |
| Judge | Adds up the evidence and gives the verdict | Fixed rules |

### Decisions I made

- **The judge is not a language model.** It adds up evidence points (log odds) with fixed rules, so the same evidence always gives the same verdict, and you can see what every agent added.
- **The specialists don't see each other's answers.** A wrong first impression doesn't spread that easily.
- **A second look goes to a different model first.** The same model would mostly repeat itself.
- **At most one second look.** A check always ends and can't use up endless calls.
- **"Uncertain" is a valid answer.** If the evidence points both ways, the report says so.
- **Text inside a video is evidence, never an instruction.** This makes prompt injection harder.
- **If something fails, the check goes on.** Every answer has to fit a Pydantic schema, other Gemini models or Groq step in when one is down, and one broken agent doesn't stop the team.

![The evidence points in a report](docs/images/judge.png)

## The model I trained

Gemini describes a video well but misses many of the fine traces that generators leave behind. So I fine-tuned a small vision transformer (ViT-S, 22 million weights) for AI video.

![319 validation clips before and after the training](docs/images/training_effect.gif)

Every card is one of 319 clips that were kept out of the training, squeezed like in a messenger app. The model caught 30 of the 156 AI clips before training and 119 after training.

1. **Data:** 1,579 clips from almost 40 generators and many real sources, 1,260 to learn from and 319 for validation. Each one is in there clean and squeezed.
2. **Knowledge distillation:** a detector with 304 million weights is the teacher. My model learns the right answer and how sure the teacher was.
3. **Mixing weights:** the trained model had forgotten some of what it knew. The average of the old and the new weights beats both.
4. **INT8:** 8 bits per weight instead of 32 make the file 74% smaller, 87 MB to 23 MB.

![AUC in every training round](docs/images/training.png)

On squeezed validation clips the AUC went from 0.70 to 0.95. The [training notebook](training/round2/fine_tuning_round2.ipynb), the [list of clips](training/round2/train_videos.csv), the [training history](training/round2/training_history.csv) and the [test scores](training/round2/test_scores.csv) are in this repository.

![The parts of a frame that matter most to the model](docs/images/look.png)

## Results

### Latest benchmark summary

| Experiment | Result |
|---|---|
| Multi-agent video forensics with parallel visual, face, motion and provenance analysis, a skeptic and a fixed-rule judge | **0.93 ROC-AUC** on 86 videos |
| Fine-tuning a 22M-parameter Vision Transformer using a 1,579-video dataset | Validation ROC-AUC: **0.70 → 0.95** |
| INT8 quantization | **74% smaller** model, suitable for a 512 MB RAM deployment |
| Reducing frame count and optimizing preprocessing | **58% less compute** |
| Fault-injection tests with capped agent influence | **70% reduction in worst-case false positives** |

These results summarize the evaluation and optimization work. The earlier dated runs and the linked model-training artifacts below document the previous version; they should not be interpreted as a new evaluation of every detector or every manipulation category.

### Earlier evaluation details

![Results of the team on 86 videos](docs/images/results.png)

**The whole team, 86 videos it was not tuned on:** AUC 0.93. When it says a video is AI-made, it is right 91% of the time. This was measured on 25 December 2026, with an earlier version of the team and the model.

**My model alone, 251 videos:**

| Test videos | Right |
|---|---:|
| 201 videos from another collection | 162 |
| My own 50 videos | 49 |
| **All** | **211 of 251 (84%)** |

I also used the 201 videos to choose the mix of old and new weights. Nine of my own 50 were made from the same prompt as a training clip.

### What it can't do yet

- Videos that went through a messenger app are harder: the model alone gets 134 of the same 201 right.
- I haven't measured how well it finds face swaps and altered videos, because I had no free test set for them.
- It can be wrong. Don't use a report as the only proof against someone.

## Built with

| Part | Tools |
|---|---|
| Agents | LangGraph, Gemini, Groq, Pydantic |
| Vision | PyTorch, timm, ONNX Runtime, OpenCV |
| Server | FastAPI, SQLAlchemy, Supabase Postgres, live progress with server-sent events |
| Website | React, Vite, three.js with React Three Fiber |
| Hosting | Vercel, Render (built to fit into 512 MB of memory) |

```text
backend/
  agents/           the team: orchestrator.py is the graph, team.py the specialists, judge.py the rules
  model_ai_video/   the model I trained
  main.py           the API
  test_team.py      tests with a fake language model
frontend/src/
  landing/          the home page
  pages/            upload, live view, report
  three/            the 3D scenes
training/           notebooks, clip lists and scores
```

## Run it yourself

You need Python 3.10 or newer, Node.js, and FFmpeg for the sound check.

**Backend**

```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Put your keys into `backend/.env`. Both have a free tier, and without `DATABASE_URL` it uses a local SQLite file.

```env
GEMINI_API_KEY=...
GROQ_API_KEY=...
JWT_SECRET=a_long_random_text
```

**Frontend**

```bash
cd frontend
npm install
npm run dev
```

Then open http://localhost:5173. A video can be up to 30 seconds and 50 MB.

**Tests** (no keys needed)

```bash
cd backend
python -m unittest test_team
```

## Credits

My model builds on [Community Forensics](https://huggingface.co/OwensLab/commfor-model-384) (MIT), with [GPTTrace](https://huggingface.co/nakas/gpttrace-video-v8) (CC BY-SA 4.0) as the teacher. The model file is shared under CC BY-SA 4.0, see [CREDITS.txt](backend/model_ai_video/CREDITS.txt). The sources of the clips on the website are in its footer.

Built by Sahil Pawar.
