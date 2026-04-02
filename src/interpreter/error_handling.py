from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class UserFacingError(RuntimeError):
    message: str

    def __str__(self) -> str:
        return self.message


def classify_aws_error(exc: BaseException) -> UserFacingError | None:
    text = str(exc)
    if "SubscriptionRequiredException" in text or "OptInRequired" in text:
        return UserFacingError(
            "Amazon Transcribe is rejecting this account with an opt-in/subscription "
            "error. This is usually an account-level enablement issue, not an IAM "
            "policy bug. If this AWS account was created on or after July 15, 2025, "
            "check whether it is still on the AWS Free account plan, which does not "
            "include access to all AWS services. Upgrading the account to the Paid "
            "account plan may be required before Amazon Transcribe works. Also verify "
            "Amazon Transcribe in the AWS console in a supported Region such as "
            "us-west-2 or us-east-1. If the console shows the same error after that, "
            "open an AWS Support case for account/service activation and include the "
            "exact error text, your AWS account ID, the Region, and the approximate "
            "timestamp."
        )
    return None
