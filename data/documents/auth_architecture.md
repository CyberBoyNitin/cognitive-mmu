# Authentication Architecture

The authentication subsystem is built around a JWT middleware that runs before
the application router. The middleware validates the bearer token on every
request, checks the issuer and audience claims, and rejects expired tokens.

## Token validation

Tokens are signed with the HS256 algorithm using a rotating signing key. The
middleware reads the public key from the configuration store and verifies the
signature before any user data is accessed. A failed verification returns a
401 response and is recorded in the security event log.

## Session handling

Successful validation attaches a principal object to the request. The principal
carries a stable customer id, a set of roles, and the token expiry time. The
authorization layer uses these roles to decide whether a route may be entered.
Refresh tokens are stored separately and are never accepted by the middleware.

## Operational notes

Token validation failures are counted per endpoint. A sustained spike in failed
validations triggers an alert. The signing key rotation procedure is documented
in the runbook and does not require restarting the application.
