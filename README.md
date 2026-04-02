# Interpreter MVP

Local macOS CLI that listens to English speech on the system default microphone,
transcribes it with Amazon Transcribe Streaming, translates it to Mandarin with
Amazon Translate, and plays Mandarin speech through the system default speaker
with Amazon Polly.

This version listens continuously and queues translated playback so Mandarin
audio does not overlap with later translations.

If you use headphones or earbuds, the app can usually keep listening while it
plays translated speech. If you use the built-in speakers, some acoustic bleed
back into the mic is still possible.

## Python and SDK note

This project targets Python 3.11.5 because that is the installed interpreter on
this laptop. Amazon's newer `aws-sdk-transcribe-streaming` package requires
Python 3.12+, so this MVP uses the older `amazon-transcribe` streaming SDK and
isolates it in a dedicated module so we can replace it later.

## Local setup

### 1. Create AWS credentials

Save the IAM user's access key in:

`~/.aws/credentials`

```ini
[interpreter]
aws_access_key_id = YOUR_ACCESS_KEY_ID
aws_secret_access_key = YOUR_SECRET_ACCESS_KEY
```

Save the region in:

`~/.aws/config`

```ini
[profile interpreter]
region = us-west-2
output = json
```

Run the app with:

```bash
AWS_PROFILE=interpreter .venv/bin/python -m interpreter doctor
```

## Amazon Transcribe opt-in error

If `run` fails with:

```text
SubscriptionRequiredException
The AWS Access Key Id needs a subscription for the service
```

that is usually an account-level Amazon Transcribe enablement problem rather
than a bad access key or missing IAM action.

If the AWS account was created on or after `July 15, 2025`, check whether the
account is still on the AWS `Free account plan`. AWS documents that the free
plan has access to only a subset of AWS services and that the `Paid account
plan` is required for access to all AWS services and features.

Then check Amazon Transcribe in the AWS console with an admin-capable identity
in `us-west-2` or `us-east-1`.

If the console shows the same error, open an AWS Support case and include:

- the exact error text
- your AWS account ID
- the Region
- the approximate timestamp

### 2. macOS permissions

Grant microphone access to your terminal app in System Settings:

`Privacy & Security > Microphone`

### 3. Install dependencies

```bash
.venv/bin/pip install -e .
```

### 4. Verify the environment

```bash
AWS_PROFILE=interpreter .venv/bin/python -m interpreter doctor
```

`doctor` now performs small live probes against STS, Translate, Polly, and
Transcribe Streaming. These probes should incur only minimal cost.

### 5. Run the MVP

```bash
AWS_PROFILE=interpreter .venv/bin/python -m interpreter run
```

To stop it from the terminal, use `Control-C`.

On macOS terminals, `Command-C` usually copies text and does not send an
interrupt to the running process.

If you lose track of a running instance, use:

```bash
AWS_PROFILE=interpreter .venv/bin/python -m interpreter status
AWS_PROFILE=interpreter .venv/bin/python -m interpreter stop
```

## Minimum IAM permissions

The IAM user needs these actions:

- `transcribe:StartStreamTranscription`
- `translate:TranslateText`
- `polly:SynthesizeSpeech`
- `sts:GetCallerIdentity`

## Status

This repository now contains:

- CLI wiring
- environment and device checks
- CoreAudio-based mic capture and speaker playback
- Transcribe Streaming wrapper
- Translate and Polly wrappers
- half-duplex orchestration loop

The next step after credentials are in place is live end-to-end testing and
latency tuning on this specific laptop.

## Speech quality

The default Polly path uses:

- `VoiceId=Zhiyu`
- `Engine=neural`
- `OutputFormat=ogg_vorbis`
- `SampleRate=24000`
- SSML with sentence pauses, lighter comma pauses, dynamic range compression,
  and a slightly slower speaking rate

This sounds more natural than the earlier raw `pcm` `16000 Hz` path.

Playback now also applies a small local loudness normalizer plus peak limiter so
different translated utterances stay closer in volume.

## Translation quality

For sermon translation, the biggest low-latency improvement is usually Amazon
Translate custom terminology. This helps with church-specific terms, Bible
terms, names, and phrases that generic machine translation often gets wrong.

Edit the sample glossary at:

`resources/sermon_terminology.sample.csv`

Then import it into your AWS account:

```bash
AWS_PROFILE=interpreter .venv/bin/python -m interpreter import-terminology \
  --translate-terminology-name sermon-terms \
  --translate-terminology-file resources/sermon_terminology.sample.csv
```

Run the interpreter with that terminology:

```bash
AWS_PROFILE=interpreter .venv/bin/python -m interpreter run \
  --translate-terminology-name sermon-terms
```

Notes:

- Amazon Translate custom terminology is case-sensitive and works on exact source
  term matches.
- Only one terminology can be applied to each `TranslateText` request.
- Amazon Translate parallel data customizes batch translation jobs, not the
  real-time `TranslateText` path used by this CLI.
