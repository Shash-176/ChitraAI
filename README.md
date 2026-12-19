# Chitra AI

**चित्र (chitra): picture.** Describe a picture in a sentence and Chitra AI paints it. Then paint over any part of it, or of your own photo, and describe what should be there instead.

- **Create:** text to image with FLUX.1 [schnell], with style presets (photo, cinematic, watercolour, folk art and more), fast or detailed quality, and reusable seeds.
- **Edit:** brush and eraser mask, undo, adjustable brush, then Stable Diffusion 1.5 Inpainting repaints only the painted area. Everything outside the mask stays pixel-for-pixel identical, at full resolution.
- Upload, drag-and-drop or paste your own image. Download results, compare before and after, undo an edit.
- Recent pictures are kept in your browser (IndexedDB). Prompts and images are not stored on the server.
- Works on phones (touch painting) and in dark mode.

Both models run on [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/), whose free plan includes 10,000 neurons a day.

## How it works

```
Browser (templates/index.html, static/js/app.js)
   │  POST /api/generate {prompt, style, quality, seed}
   │  POST /api/edit     {image, mask, prompt, strength, seed}
   ▼
Flask (chitra/__init__.py)  validation · per-IP and daily rate limits · security headers
   │
   ├─ chitra/imaging.py     decode uploads, grow the mask, resize to 8-px multiples ≤ 512,
   │                         composite the model output back into the original
   └─ chitra/cloudflare.py  Workers AI REST client with friendly error mapping
          @cf/black-forest-labs/flux-1-schnell
          @cf/runwayml/stable-diffusion-v1-5-inpainting
```

## Run it locally

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                 # then fill in the two Cloudflare values
python app.py                                        # http://localhost:5000
pytest                                               # 49 tests, no network needed
```

### Getting the Cloudflare values

1. Sign in at [dash.cloudflare.com](https://dash.cloudflare.com) (a free account works).
2. Go to **AI → Workers AI → Use REST API**.
3. Copy the **Account ID**, and click **Create a Workers AI API Token** to make a token.
4. Put them in `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Keep the token secret.

## Deploy on Render

The repo includes a [Blueprint](render.yaml) for a free Python web service:

1. In Render, choose **New → Blueprint** and select this repository.
2. Enter `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` when asked.
3. Deploy. Health check: `/healthz`.

Free Render services sleep after 15 minutes without traffic; the first visit after that takes about a minute.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CLOUDFLARE_ACCOUNT_ID` | (required) | Cloudflare account that runs the models |
| `CLOUDFLARE_API_TOKEN` | (required) | Token with Workers AI permission |
| `RATE_LIMIT_PER_MINUTE` | 6 | Requests per visitor per minute |
| `RATE_LIMIT_PER_DAY` | 60 | Requests per visitor per day |
| `GLOBAL_DAILY_LIMIT` | 250 | Requests per day for the whole site, to stay inside the free allowance |
| `INPAINT_MAX_SIDE` | 512 | Long side sent to the inpainting model |
| `AI_TIMEOUT_SECONDS` | 120 | Timeout for each Workers AI call |
| `MAX_IMAGE_MB` | 12 | Largest image accepted for editing |

Rate limits are kept in memory, so the app runs a single Gunicorn worker with threads.

## Security

Secrets come from environment variables only; `.env` is git-ignored. An earlier version of this repo committed a `.env` file. Treat any key that was in it as exposed: revoke it and never reuse it.
