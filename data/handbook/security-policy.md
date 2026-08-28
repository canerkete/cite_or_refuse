# Information Security Policy

Applies to all Vantail staff and contractors. Vantail is a fictional company; this
handbook exists to give the assistant a realistic corpus to answer from.

## Accounts and authentication

All accounts must use single sign-on through the company identity provider.
Local passwords are only permitted for systems that cannot support SSO, and each
one must be stored in the company password manager, never in a personal vault.

Multi-factor authentication is mandatory for every employee without exception.
Hardware security keys are issued to the engineering and finance teams; everyone
else uses an authenticator app. SMS codes are not accepted as a second factor.

Passwords for non-SSO systems must be at least 16 characters. We do not enforce
periodic rotation, because forced rotation produces weaker passwords in practice.
Passwords are rotated only when there is evidence of compromise.

## Devices

Every laptop must have full-disk encryption enabled before it is issued. The IT
team verifies this during provisioning and re-checks quarterly.

Screen lock must engage after 5 minutes of inactivity on laptops and 2 minutes
on phones.

Personal devices may access email and chat, but never production systems or
customer data.

## Reporting an incident

Report suspected security incidents to the security channel immediately, and in
any case within 1 hour of noticing. Do not attempt to investigate or contain the
incident yourself unless you are on the security on-call rotation.

There is no penalty for reporting something that turns out to be harmless. There
is a penalty for staying quiet about something that turns out not to be.

## Access reviews

Access to production systems is reviewed every quarter. Any account that has not
been used in 60 days is suspended automatically and can be reinstated by request.

Departing staff have all access revoked on their last working day, before the
exit conversation, not after it.
