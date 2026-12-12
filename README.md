# Movie Dialogue Generator

**Try it live:** https://maustin15.github.io/fellowship-ai-portal/

A small GPT model trained on ~300,000 lines of movie dialogue. Click Generate and it writes new dialogue one character at a time, right in your browser.

Built during the Open Avenues Foundation Build Project "AI-Powered Text Generation Portal" (Oct–Nov 2026), led by Uttara Ravi.

## What I built

| Step | Folder | What it does |
|---|---|---|
| Scrape | `hw1_web_scraping` | Pulls 250 countries from a website into a CSV with requests and BeautifulSoup |
| Clean | `hw2_text_cleaning` | Cleans ~300,000 lines of corrupted movie dialogue with Python regex |
| Experiment | `hw3_nanogpt` | Trains nanoGPT on Shakespeare and tests how settings change the loss |
| Train + serve | `myNanoGPT` | Trains the model on the cleaned movie data and serves it with Flask |
| Live demo | `index.html`, `model.bin` | The same trained model running in the browser with JavaScript |

## Results

- 0.8M-parameter GPT model trained on CPU
- Lowered validation loss from 1.89 to 1.75 across 5 tuning experiments
- Cut generation time in the Flask app from ~15 seconds to ~1 second by loading the model once at startup
- Ported the model to run in the browser so anyone can try it with no setup

The output is partly made-up words. That's expected for a model this small trained for a few minutes on a laptop, but it clearly picks up the shape of movie dialogue.

## Tools

Python, PyTorch, nanoGPT, Flask, JavaScript, regex, BeautifulSoup, Git
