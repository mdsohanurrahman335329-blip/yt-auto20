# yt-auto20
Automated history / war / untold-stories documentary pipeline (GitHub Actions, free-tier stack).

## What a run does (3 runs per day)
1. Picks a topic (history/war weighted mix; never repeats - the ledger is cached between runs).
2. Researches it (OpenAlex + Crossref scholarly abstracts, Wikipedia for narrative context).
3. Writes a cited 8-12 minute script, narrates it, cuts a visual every ~6 seconds from licensed footage/photos
   (Pexels, Pixabay, NASA, Wikimedia Commons, Internet Archive/Prelinger public-domain films) with varied camera moves.
4. Burns subtitles, runs the quality gate, builds a thumbnail, uploads to Google Drive (`outputs`, kept 7 days).
5. Publishing to YouTube/Facebook is **OFF** until you enable it (see below).

## Review first, publish later
* Watch the videos in the Drive `outputs` folder.
* To turn publishing on: add repo secrets `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN`
  (scope `youtube.upload`), then change `ENABLE_PUBLIC_PUBLISHING: "false"` to `"true"` in `.github/workflows/auto_docu.yml`
  (the test suite guards the default; update `tests/` accordingly when you flip it).
  Uploads are **private** by default; set variable `YOUTUBE_PRIVACY_STATUS` to `unlisted` or `public` when happy.

## Key config (`config.yaml`)
* `pipeline.primary_episode_enabled: false` - one pipeline per run (saves ~60% of render time).
* `footage.target_cut_seconds: 6.0` - visual cut length.
* `documentary.min_moving_footage_ratio: 0.25` - share of scenes that must be real video (rest may be archival stills).
* `channel.niche`, `category_mix` - topic selection.

## Notes
* Public repo: Actions are free and unlimited (4 vCPU). Private repo: 2 vCPU and 2,000 free minutes/month - too little for 3 runs/day.
* Google Drive scope `drive.file` can only see folders the app created; if uploads fail with 404, let the app create the root folder.
* YouTube monetization: make each video distinct (topic, angle, voice-over wording). Template-looking mass-produced uploads risk the "inauthentic content" policy.
