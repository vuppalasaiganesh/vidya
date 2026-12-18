"""AWS for Vidya: understand a request, plan the exact API calls, apply only with approval.

Vidya reads your account freely (Describe/List/Get calls), but every change
goes through plan -> person approves -> apply:

* `aws_plan` validates the call against the service model, runs an EC2
  DryRun where supported, tags new resources `created-by=vidya`, and
  returns a plan id with a plain summary and a destructive flag.
* `aws_apply` (risk `cloud`) runs a saved plan; the person sees the exact
  service, operation, region and parameters before saying yes.

Hard limits, whatever is approved: no IAM users, access keys, login
profiles, or policies granting `*`; no disabling CloudTrail, GuardDuty or
Config; regions and EC2 instance sizes are limited to an allowlist; at most
`max_changes` applied changes per session.

Credentials come from your own AWS profile (`aws configure sso` or a named
profile). Use a dedicated IAM role with only the permissions Vidya needs and
an AWS Budgets alert. Vidya never sees or types keys.
"""
import itertools
import json
import re

from agents import Tool, schema

READ_PREFIXES = ("Describe", "List", "Get", "Head", "Lookup", "Search", "Check", "Estimate", "Validate", "Preview")
BLOCKED = {
    "iam": {"CreateUser", "CreateAccessKey", "CreateLoginProfile", "UpdateLoginProfile", "AttachUserPolicy",
            "PutUserPolicy", "AddUserToGroup", "DeleteRolePermissionsBoundary", "CreateSAMLProvider",
            "UpdateAssumeRolePolicy"},
    "cloudtrail": {"StopLogging", "DeleteTrail", "UpdateTrail", "PutEventSelectors"},
    "guardduty": {"DeleteDetector", "UpdateDetector", "DisassociateFromMasterAccount"},
    "config": {"StopConfigurationRecorder", "DeleteConfigurationRecorder", "DeleteDeliveryChannel"},
    "organizations": None,  # every organizations change
    "account": None,
    "billing": None,
    "sts": {"AssumeRole", "GetFederationToken"},
}
DESTRUCTIVE = re.compile(r"^(Delete|Terminate|Remove|Detach|Disassociate|Deregister|Revoke|Disable|Stop|Purge|Reset)")
DEFAULT_TYPES = re.compile(r"^(t3|t3a|t4g|m7g|m7i|c7g|c7i|r7g)\.(nano|micro|small|medium|large|xlarge)$")


def snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class AWS:
    def __init__(self, session=None, regions=("us-east-1",), instance_types=DEFAULT_TYPES, max_changes=10):
        if session is None:
            import boto3
            session = boto3.Session()
        self.session, self.regions = session, tuple(regions)
        self.instance_types, self.max_changes = instance_types, max_changes
        self.plans, self.counter, self.applied = {}, itertools.count(1), 0

    def client(self, service, region):
        if region not in self.regions:
            raise ValueError(f"Region {region} is not allowed. Allowed: {', '.join(self.regions)}.")
        return self.session.client(service, region_name=region)

    def operation(self, client, name):
        model = client.meta.service_model
        if name not in model.operation_names:
            close = [o for o in model.operation_names if name.lower() in o.lower()][:8]
            raise ValueError(f"{model.service_name} has no operation {name}. Similar: {close}")
        return model.operation_model(name)

    def services(self):
        return ", ".join(self.session.get_available_services())

    def describe(self, service, operation, region=None, params=None):
        region = region or self.regions[0]
        if not operation.startswith(READ_PREFIXES):
            raise ValueError("aws_read only runs Describe/List/Get-style calls. Use aws_plan for changes.")
        client = self.client(service, region)
        self.operation(client, operation)
        result = getattr(client, snake(operation))(**(params or {}))
        result.pop("ResponseMetadata", None)
        return json.dumps(result, default=str)[:12000]

    def help(self, service, operation):
        client = self.client(service, self.regions[0])
        op = self.operation(client, operation)
        shape = op.input_shape
        members = {k: v.type_name for k, v in (shape.members.items() if shape else [])}
        required = list(shape.required_members) if shape else []
        doc = re.sub(r"<[^>]+>", "", op.documentation or "")[:1500]
        return json.dumps(dict(operation=operation, required=required, parameters=members, documentation=doc))

    def blocked(self, service, operation, params):
        rule = BLOCKED.get(service, set())
        if rule is None or operation in rule:
            return f"{service}:{operation} is never done by Vidya; a person must do it in the console"
        text = json.dumps(params or {})
        if service == "iam" and re.search(r'"Action"\s*:\s*(\[\s*)?"\*"|"Action"\s*:\s*(\[\s*)?"[a-z0-9-]+:\*"', text):
            return "IAM policies with wildcard actions are not allowed"
        if service == "ec2" and operation == "RunInstances":
            kind = (params or {}).get("InstanceType", "")
            if not self.instance_types.match(kind):
                return f"instance type {kind or '(none)'} is outside the allowed sizes"
            if (params or {}).get("MaxCount", 1) > 3:
                return "at most 3 instances per request"
        if re.search(r'"0\.0\.0\.0/0"', text) and re.search(r'"FromPort"\s*:\s*(22|3389)\b', text):
            return "opening SSH or RDP to the whole internet is not allowed"
        return None

    def plan(self, service, operation, params=None, region=None, reason=""):
        region = region or self.regions[0]
        params = dict(params or {})
        client = self.client(service, region)
        self.operation(client, operation)
        why = self.blocked(service, operation, params)
        if why:
            raise ValueError(why)
        tag = {"Key": "created-by", "Value": "vidya"}
        if service == "ec2" and operation in ("RunInstances", "CreateVolume", "CreateSecurityGroup", "CreateVpc"):
            kind = {"RunInstances": "instance", "CreateVolume": "volume", "CreateSecurityGroup": "security-group",
                    "CreateVpc": "vpc"}[operation]
            params.setdefault("TagSpecifications", []).append({"ResourceType": kind, "Tags": [tag]})
        shape = client.meta.service_model.operation_model(operation).input_shape
        from botocore.validate import validate_parameters
        try:
            validate_parameters(params, shape)
        except Exception as exc:
            req = list(shape.required_members) if shape else []
            valid = list(shape.members) if shape else []
            raise ValueError(f"{exc}\nValid parameters for {service}:{operation} (required {req}): {valid}") from exc
        check = "not available for this operation"
        if service == "ec2":
            import botocore.exceptions
            try:
                getattr(client, snake(operation))(DryRun=True, **params)
            except botocore.exceptions.ClientError as exc:
                code = exc.response["Error"]["Code"]
                check = "permissions OK" if code == "DryRunOperation" else f"would fail: {code}"
            except TypeError:
                pass
        ident = f"plan-{next(self.counter)}"
        self.plans[ident] = dict(service=service, operation=operation, region=region, params=params,
                                 destructive=bool(DESTRUCTIVE.match(operation)), reason=reason)
        return json.dumps(dict(plan=ident, dry_run=check, **self.plans[ident]), default=str)

    def apply(self, plan):
        if plan not in self.plans:
            pending = sorted(self.plans) or "none"
            raise ValueError(f"Unknown plan id {plan!r}; pending plans: {pending}. Create one with aws_plan.")
        if self.applied >= self.max_changes:
            raise ValueError(f"Change limit of {self.max_changes} reached for this session.")
        p = self.plans.pop(plan)
        result = getattr(self.client(p["service"], p["region"]), snake(p["operation"]))(**p["params"])
        self.applied += 1
        result.pop("ResponseMetadata", None)
        return f"Applied {plan}: {p['service']}:{p['operation']} in {p['region']}.\n" + json.dumps(result, default=str)[:6000]

    def summary(self, plan):
        p = self.plans.get(plan)
        if not p:
            return plan
        return (f"{'DESTRUCTIVE ' if p['destructive'] else ''}{p['service']}:{p['operation']} in {p['region']} "
                f"with {json.dumps(p['params'], default=str)[:800]}" + (f" (reason: {p['reason']})" if p["reason"] else ""))

    def tools(self):
        args = dict(service=("string", "boto3 service name, e.g. ec2, s3, lambda"),
                    operation=("string", "API operation, e.g. DescribeInstances"),
                    region=("string", f"One of {', '.join(self.regions)}"),
                    params=("object", "API parameters"))
        return [
            Tool("aws_services", "List AWS services available.", schema(), self.services, "read"),
            Tool("aws_help", "Show an operation's parameters and documentation.",
                 schema(["service", "operation"], service=args["service"], operation=args["operation"]),
                 self.help, "read"),
            Tool("aws_read", "Run a read-only Describe/List/Get call.", schema(["service", "operation"], **args),
                 self.describe, "read", untrusted=True),
            Tool("aws_plan", "Prepare a change (create, modify, delete). Nothing happens until aws_apply.",
                 schema(["service", "operation", "params", "reason"], **args,
                        reason=("string", "Why, in one sentence, for the approver")), self.plan, "read"),
            Tool("aws_apply", "Apply a prepared plan. The person approves each one.",
                 schema(["plan"], plan=("string", "Plan id from aws_plan")), self.apply, "cloud",
                 explain=lambda a: self.summary(a.get("plan"))),
        ]
