# Troubleshooting and Frequently Asked Questions

## 1. Common Issues and Verified Remedies

### Frontend returns network error or blank player list
- **Cause:** Backend server on `127.0.0.1:8010` is stopped or bound to a different port.
- **Check:** Run `Invoke-RestMethod http://127.0.0.1:8010/api/health`. Verify `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8010` in `.env`.

### AI Agent responds with "Grounded Local Engine" even after entering an API key
- **Cause:** Either the external provider returned HTTP `429` (quota exhausted), timed out, or the selected model ID is unavailable on that endpoint.
- **Check:** Open the **AI API** modal in the top bar and click **Test**. Review the exact status message returned by `POST /api/settings/ai-config/test` and select a live model from the searchable dropdown (`POST /api/settings/ai-config/models`).

### Video upload rejected with HTTP `400`
- **Cause:** `validate_video_file()` in `cv_worker.py` detected a corrupted container, unsupported codec, or non-video payload renamed to `.mp4`.
- **Remedy:** Re-encode the clip to standard H.264/MP4 (`ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p output.mp4`) and ensure file size is below `MAX_UPLOAD_MB` (`500 MB`).

### RF-DETR fails with tensor shape mismatch during custom resolution experiments
- **Cause:** RF-DETR requires input resolution strictly divisible by `32` (`640`, `768`, `960`).
- **Remedy:** Keep resolution presets managed by `hardware_profile.py` (`low`/`medium`/`high`) or select multiples of `32`.

---

## 2. Frequently Asked Questions

**Does the platform work without any external AI API key?**  
Yes. Dual-pool catalog search, all three ML/DL models, Decision Engine, filtered Model 2 similarity, Budget XI, Custom CSV evaluation, GPU Video CV, Local TF-IDF RAG, and the offline deterministic `/agent` engine all execute locally with zero external API calls.

**Why are Goalkeepers (`GK`) excluded from Models 1, 2, and 3?**  
Outfield tactical statistics (key passes, dribbles, non-penalty conversion, tackles) do not describe goalkeeper shot-stopping or sweeping performance. `master_players_outfield_clean.csv` contains strictly `DEF`, `MID`, and `FWD` players; NextGen `GK` rows remain searchable for squad browsing and valuation lookup with a clear UI disclaimer.

**Does a 94% style-similarity score mean an Egyptian Premier League player is equal in quality to Lionel Messi?**  
No. Model 2 measures cosine similarity of standardized statistical profile shapes (for example, high passing-to-shooting ratio and dribble volume share relative to position), not absolute league-adjusted quality. League strength and peak output quality are evaluated separately by Model 3 (`xRating`, `league_power_rating`, and `U23 Breakout Probability`).

**Are API keys stored in browser cookies?**  
No. First-party cookies in `frontend/src/lib/cookies.ts` store only non-sensitive UI preferences (theme, language, dataset, filters, shortlist). API keys live strictly in backend memory or local untracked `.env` files.
