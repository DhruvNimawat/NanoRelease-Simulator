# GitHub and Streamlit deployment guide

## Repository creation (one-time)

1. Sign in to https://github.com/new.
2. Repository name: `nanorelease-simulator`.
3. Choose **Private** while the original-source reuse terms and student/project data are reviewed.
4. Do not add a generated README, `.gitignore`, or license (the provided project already contains these).
5. Create the empty repository.
6. Return to ChatGPT and share the repository URL so the connected GitHub integration can populate the initial files, or follow the manual Git instructions below.

## Manual alternative on your own machine

Unpack this repository-ready archive, open Terminal in the folder containing `app.py`, and run:

```bash
git init -b main
git add .
git commit -m "Add NanoRelease Simulator V3 source and research documentation"
git remote add origin https://github.com/YOUR_USERNAME/nanorelease-simulator.git
git push -u origin main
```

GitHub may prompt you to authenticate in the browser. Never paste access tokens or passwords into chat.

## Website launch

1. Open https://share.streamlit.io/ and sign in using GitHub.
2. Select the repository and branch `main`.
3. Use `app.py` as entrypoint, and deploy.
4. Verify the site in a real browser against `docs/DEPLOY_AND_ACCEPTANCE.md`.

**Privacy:** a public Streamlit app requires consideration of where the source data can be redistributed. Keep the repository private pending review. The app's calculations and Evidence Passport are exploratory, not clinical tools.
