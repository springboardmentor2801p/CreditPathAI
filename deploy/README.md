# Deploying to AWS

## One-time setup
1. In the AWS console pick a region, open **CloudFormation → Create stack**, and upload
   `cloudformation.yml`. It needs a default VPC in that region. Set `CreateOIDCProvider` to `no`
   if IAM → Identity providers already lists `token.actions.githubusercontent.com`.
   Tick the IAM capabilities box and create the stack.
2. In GitHub: **Settings → Secrets and variables → Actions → Variables**, add from the stack's
   **Outputs** tab:

   | Variable | Stack output |
   |---|---|
   | `AWS_ROLE_ARN` | `RoleArn` |
   | `AWS_REGION` | `Region` |
   | `ECR_REPOSITORY` | `EcrRepository` |
   | `INSTANCE_ID` | `InstanceId` |

3. Push to `govind`, or re-run its latest *Test and deploy* run. The app is at the stack's
   `Url` output. (`main` in this repository holds a different codebase, so it is not used.)

## HTTPS
Point a domain's A record at the instance's Elastic IP, add the repository variable
`SITE_ADDRESS` with that domain (no `http://`), and re-run the workflow.

## Operating
- Shell: EC2 console → the instance → **Connect → Session Manager**.
- Logs: `cd /opt/creditpath && sudo docker compose logs --tail 100`
- Roll back: revert the commit on `govind` and push.

## Cost and limits
- You pay for the instance, its 20 GB disk, the public IPv4 address and ECR storage, unless
  free-tier credits cover them. Deleting the stack removes these, including pushed images.
- The API is public and has no authentication. Don't send real borrower data over plain HTTP.
- One instance: each deploy causes a few seconds of downtime. OS patching is manual
  (`sudo dnf upgrade`).
