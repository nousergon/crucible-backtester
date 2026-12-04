# provider-linkage-guard: asserts-absence -- these keys are REMOVED from the Lambda environment.
# shellcheck shell=bash
# Environment keys deploy_concordance.sh strips from the concordance Lambda on every deploy.
# ANTHROPIC_API_KEY (alpha-engine-config-I6789): a provider credential is a router bypass
# (llm-egress-proxy-policy §2a). The target-model call authenticates to the router edge with
# the function's own KREPIS_ROUTER_CREDENTIAL_SECRET (I2997, I7878). Kept in its own file so the
# guard's absence marker covers this list and nothing else in the deploy script.
LAMBDA_ENV_DENIED_KEYS=(GITHUB_TOKEN ANTHROPIC_API_KEY)
