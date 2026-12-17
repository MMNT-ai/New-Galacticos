# New Galácticos — DEPI Graduation Defense Package
**Engineered by:** Khaled Rabbah & Mohamed Mostafa  
**Initiative:** Digital Egypt Pioneers Initiative (DEPI) — MCIT

This folder organizes every core technical component of **New Galácticos** by concept so examiners, instructors, and engineers can inspect the exact production code and walkthrough notebooks directly during Q&A.

## Directory Map

| Folder | What's Inside |
|---|---|
| `presentation/` | Final interactive DEPI presentation (`New_Galacticos_DEPI_Story.pptx`) + 83-page O'Reilly-style Technical Reference (`New_Galacticos_Complete_Technical_Reference.pdf`). |
| `01_data_collection_and_preprocessing/` | Multi-key API-Football collector across 36 leagues, unified database builder, `Data_Preprocessing.ipynb`, and semantic MNAR `preprocessing.py`. |
| `ml and dl/` | All 4 production notebooks (`Data_Preprocessing`, `Tactical_Role_Classifier`, `Playing_Style_Matching`, `U23_Breakout_Detector`) + `deep/` (PyTorch neural architectures) + `ml/` (GBDT ensembles, preprocessing, evaluation, inference, and Partnership Decision Engine). |
| `cv/` | Complete Computer Vision pipeline organized into 5 concept folders (`01_detection_of_football`, `02_tracking_and_reid`, `03_pitch_homography_and_calibration`, `04_event_extraction_and_41_features`, `05_chunked_video_orchestration`) + unified `CV_Pipeline_Complete_Walkthrough.ipynb`. |
| `agent/` | Complete AI Scouting Agent & Local RAG organized into 4 concept folders (`01_llm_provider_routing`, `02_tool_calling_and_agent_loop`, `03_local_rag_engine`, `04_live_web_scouting_and_grounding`) + unified `Agent_and_RAG_Complete_Walkthrough.ipynb`. |
