# Deploying the Streamlit demo on Microsoft Azure

The target is **Azure Container Apps** with a Linux AMD64 image in a private Azure Container Registry (ACR). Use HTTP ingress with automatic transport and target port 8501. Streamlit needs a persistent WebSocket connection. See [Azure ingress](https://learn.microsoft.com/en-us/azure/container-apps/ingress-overview) and [managed identity for private images](https://learn.microsoft.com/en-us/azure/container-apps/managed-identity-image-pull).

## Local release check

Run these commands from the repository root in PowerShell. Use only trusted weights. The Docker build includes the Yelp MLP, Yelp LSTM, PubMed LSTM, their vocabularies and PubMed thresholds. Never publish this image to a public registry. The Docker context excludes training data, notebooks, local environments, credentials and Google News vectors.

```powershell
docker build --platform linux/amd64 --target azure -t nlp-text-prediction:phase6 .
docker run --rm -p 127.0.0.1:8502:8501 nlp-text-prediction:phase6
```

Open [the local container](http://127.0.0.1:8502). Test **Compare both**, a PubMed sample and the error charts. Stop the foreground container with Ctrl+C. A checkout without weights can build with `--target runtime` for the reports and UI checks. GitHub Actions uses only that target.

## Before uploading

Confirm model and dataset distribution rights, select the Azure subscription and review [Container Apps pricing](https://azure.microsoft.com/en-us/pricing/details/container-apps/) and [ACR pricing](https://azure.microsoft.com/en-us/pricing/details/container-registry/). The following release commands upload private artifacts and create a public endpoint. They are separate from CI.

Use an existing resource group, Container Apps environment, private registry and user-assigned managed identity authorized to pull the repository. Follow the registry's permission mode when assigning the pull role. The deploying account needs push access and permission to use the identity. Install Docker, Azure CLI and its containerapp extension. Replace each placeholder before use.

```powershell
az login
az account set --subscription "<subscription-id>"
az account show --query "{name:name,id:id}" -o table
$group = "<resource-group>"
$environment = "<container-apps-environment>"
$registry = "<registry-name>"
$identity = "<managed-identity-resource-id>"
$app = "nlp-text-prediction"
$server = az acr show --name $registry --query loginServer -o tsv
if ($LASTEXITCODE -ne 0 -or !$server) { throw "Registry lookup failed" }
$tag = Get-Date -Format "yyyyMMddHHmmss"
$image = "$server/${app}:$tag"
az acr login --name $registry
if ($LASTEXITCODE -ne 0) { throw "Registry login failed" }
docker tag nlp-text-prediction:phase6 $image
if ($LASTEXITCODE -ne 0) { throw "Tagging failed" }
docker push $image
if ($LASTEXITCODE -ne 0) { throw "Push failed" }
```

## First release

The starting allocation is 2 vCPUs and 4 GiB of RAM with at most one replica. Scaling to zero allows cold starts. Check the first prediction after an idle period before adding the link to a CV.

```powershell
az containerapp create --name $app --resource-group $group --environment $environment `
  --image $image --registry-server $server --registry-identity $identity `
  --user-assigned $identity --ingress external --target-port 8501 --transport auto `
  --cpu 2.0 --memory 4.0Gi --min-replicas 0 --max-replicas 1
if ($LASTEXITCODE -ne 0) { throw "Container App creation failed" }
$fqdn = az containerapp show -g $group -n $app --query properties.configuration.ingress.fqdn -o tsv
Invoke-RestMethod "https://$fqdn/_stcore/health"
```

Verify the HTTPS site with synthetic examples. The health endpoint checks the server only. Configure [HTTP health probes](https://learn.microsoft.com/en-us/azure/container-apps/health-probes) on port 8501 at `/_stcore/health` if needed. Record the previous working image tag before each update. Deploy a new immutable tag with `az containerapp update -g $group -n $app --image $image`. Use the previous image tag in the same command to roll back.
