# Deploying

The `Dockerfile` builds the web app with OpenFOAM v1912 (the Ubuntu 24.04 package, the version
the CI tests and the validation use), so cases run from the browser without installing
anything. code_saturne is not included; the app then offers OpenFOAM only.

## Run locally

```bash
docker build -t cfd-case-generator .
docker run --rm -p 8501:8501 cfd-case-generator              # → http://localhost:8501
```

Pass API keys with `-e`, e.g. `-e GEMINI_API_KEY=…` or `-e ANTHROPIC_API_KEY=…`; the sidebar
preselects the provider whose key it finds. Without a key, visitors paste their own.

The same image runs the command-line tool in the OpenFOAM environment:

```bash
docker run --rm -v "$PWD/out:/out" cfd-case-generator \
    python -m app.cli generate examples/dam_break.json -o /out/dambreak --run
```

(The container runs as uid 1000; on Linux, `out/` must be writable by that user.)

## Settings

| Variable | Default | Effect |
|---|---|---|
| `CFD_RUN_TIMEOUT` | `1800` | Wall-clock limit of one solver run, in seconds. A run that reaches it is stopped and reported; the repair agent does not retry it. |
| `PORT` | `8501` | Port the web app listens on. |
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` | | Provider keys used when the visitor leaves the key field empty. |
| `GEMINI_MODEL`, `GROQ_MODEL`, `CFD_CLAUDE_MODEL` | | Default model of each provider. |

## Online demo on Streamlit Community Cloud (free)

The repository deploys as it is: `packages.txt` installs OpenFOAM, MPI and gmsh, and the app
loads OpenFOAM's environment itself at start-up (`app/foam_env.py`), as no shell sources it
there.

1. On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose
   **Create app → Deploy a public app from GitHub**.
2. Repository: `<you>/cfd-case-generator`, branch `main`, main file path `app/main.py`.
   Under **Advanced settings**: Python **3.12**, and the secrets (TOML), for example:

   ```toml
   CFD_RUN_TIMEOUT = "600"          # one visitor cannot hold the CPU for long
   GEMINI_API_KEY = "…"             # optional: then every visitor uses your key and quota
   ```

   Root-level secrets reach the app as environment variables.
3. **Deploy.** The first build installs OpenFOAM and takes several minutes. The app sleeps
   after a few days without visitors and wakes on the next visit. Each push to `main`
   redeploys it.

The free tier has about 1 GB of memory and shared CPUs: the quick checks and the small 2-D
cases run, while large or long transient cases are better run locally or in Docker.

## Online demo on Hugging Face Spaces (PRO account)

Since 2026, Docker Spaces need a Hugging Face PRO subscription; free accounts can only create
static Spaces. With PRO, a CPU Space (2 vCPU, 16 GB) runs the quick checks in seconds and the
2-D cases in minutes.

1. On huggingface.co: **New Space**, SDK **Docker** (blank template), hardware **CPU basic**.
2. Push only what the image needs (the Hub refuses binary files such as the README's PNGs and
   GIFs unless they go through its Xet storage), with a Space README (a Space reads its settings
   from the README's front matter):

   ```bash
   git clone https://huggingface.co/spaces/<you>/<space> ../space
   git archive HEAD Dockerfile .dockerignore docker app templates examples requirements.txt LICENSE \
       | tar -x -C ../space
   cd ../space
   cat > README.md <<'MD'
   ---
   title: CFD Case Generator
   emoji: 🌊
   colorFrom: blue
   colorTo: green
   sdk: docker
   app_port: 8501
   pinned: false
   short_description: Plain-English flow problems to OpenFOAM cases, run live
   ---
   Describe a flow in plain English; get an OpenFOAM case, run it and check the result.
   Source code: https://github.com/<you>/cfd-case-generator
   MD
   git add -A && git commit -m "Deploy" && git push
   ```

   `git push` asks for your Hugging Face user name and, as password, an access token with
   **write** permission (huggingface.co → Settings → Access Tokens). To update the Space later,
   repeat the `git archive` line (it overwrites the files) and commit and push again.
3. In the Space **Settings → Variables and secrets**:
   - `CFD_RUN_TIMEOUT` = `600` (variable) keeps one visitor from holding the CPU for long.
   - An API key as a **secret** only if you accept that every visitor uses it (and its
     quota). Without one, visitors paste their own key, which stays in their session.

The Space builds the image (about 5 minutes), then sleeps after 48 hours without visitors
and wakes on the next visit. Each visitor's run lives in their browser session: a page reload
during a run loses the live monitor (the run itself is stopped at `CFD_RUN_TIMEOUT`).
