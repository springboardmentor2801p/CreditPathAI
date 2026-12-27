# Deployment

GitHub Actions → ECR → one EC2 instance (Docker Compose: app + Caddy), deployed over SSM.
Setup steps are in [README.md](README.md).

- `cloudformation.yml`: all AWS resources and the GitHub OIDC deploy role. No stored AWS keys.
- `../.github/workflows/deploy.yml`: tests on PRs and `govind`; deploys from `govind` once the
  repository variables exist. `main` holds an unrelated codebase.
- `deploy.sh`: sends the compose file and Caddyfile to `/opt/creditpath` and restarts the stack,
  rolling back if the new image never becomes healthy.
- Changing `UserData` in the template does not update a running instance.
- No SSH: use SSM Session Manager.
