# Streamlit on Azure Container Apps

[Open the live demo](https://nlp-text-prediction-app.nicehill-20e3b8d0.francecentral.azurecontainerapps.io/) ? [Back to the project](../README.md)

The public app serves predictions over HTTPS. Azure pulls the Linux AMD64 image from a private GitHub Container Registry (GHCR) package. The model files stay out of Git. GitHub Actions checks the public build, and the maintainer publishes the full image separately.

| Build target | Contents | Use |
|---|---|---|
| `runtime` | Streamlit, reports, figures and training histories | Public checkout and CI |
| `azure` | Runtime plus the [required model files](../models/README.md) | Private image for interactive predictions |

## Local release check

Run these commands from the repository root in PowerShell. Use only trusted weights. The Docker build includes the Yelp MLP, Yelp LSTM, PubMed LSTM, their vocabularies and PubMed thresholds. Never publish this image to a public registry. The Docker context excludes training data, notebooks, local environments, credentials and Google News vectors.

```powershell
docker build --platform linux/amd64 --target azure -t nlp-text-prediction:local .
docker run --rm -p 127.0.0.1:8502:8501 nlp-text-prediction:local
```

Open [the local container](http://127.0.0.1:8502). Test **Compare both**, a PubMed sample and the error charts. Stop the foreground container with Ctrl+C. A checkout without weights can build with `--target runtime` for the reports and UI checks. GitHub Actions uses only that target.

## Publish a private release

Confirm the distribution rights for the model artifacts before uploading. The first release used `ghcr.io/mostafah00/nlp-text-prediction:1.0`. Use your own lowercase GitHub username and a fresh tag for each release. Check that the package is private before reusing an existing package name.

Use a short-lived GitHub personal access token (classic) with `write:packages` for the [GHCR login](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). Enter it at the password prompt. Keep tokens out of files and command history.

```powershell
$owner = "<github-username>"
$tag = Get-Date -Format "yyyyMMddHHmmss"
$image = "ghcr.io/$owner/nlp-text-prediction:$tag"
docker login ghcr.io -u $owner
if ($LASTEXITCODE -ne 0) { throw "Login failed" }
docker tag nlp-text-prediction:local $image
if ($LASTEXITCODE -ne 0) { throw "Tagging failed" }
docker push $image
if ($LASTEXITCODE -ne 0) { throw "Push failed" }
```

Record the tag and digest from the push. Check the package visibility in GitHub Packages.

## Configure Azure Portal

Create a **Container App** with **Container image** as the deployment source. The demo uses an existing Container Apps environment in France Central. Disable the quickstart image and select **Docker Hub or other registries**.

| Setting | Value |
|---|---|
| Image type and registry | Private, `ghcr.io` |
| Registry credentials | GitHub username and a separate classic token with only `read:packages` and access to the package |
| Image and tag | `<github-username>/nlp-text-prediction:<tag>` |
| Command and arguments | Leave blank to use the Dockerfile defaults |
| Workload | Consumption, 2 vCPUs and 4 GiB RAM |
| [Ingress](https://learn.microsoft.com/en-us/azure/container-apps/ingress-how-to) | External HTTP, automatic transport, target port `8501`, insecure connections disabled |

Rotate the registry credential in Azure before it expires. For a low-traffic demo, consider a minimum of zero replicas and a maximum of one. This can delay the first request after an idle period. Review [Container Apps pricing](https://azure.microsoft.com/en-us/pricing/details/container-apps/) and monitor usage.

## Verify and update

1. Check [Streamlit health](https://nlp-text-prediction-app.nicehill-20e3b8d0.francecentral.azurecontainerapps.io/_stcore/health) for `ok`. This checks the server only.
2. Open the public URL in a private browser window. Select **Positive**, **Compare both** and **Compare ratings**. Verify that both Yelp models return a rating.
3. In **PubMed subjects**, select **Diabetes** and **Classify abstract**. Check the scores for all 14 subjects. Open **Model comparison** and check the training curves.
4. For updates, record the working image tag, deploy the new tag as a revision and repeat the checks. If a check fails, restore the previous working revision or redeploy its tag.
