# Security policy

## Supported versions

Security fixes are made in the latest release of fempy.

## Reporting a vulnerability

Please do not report security issues in public issues or pull requests.
Report them privately instead, through GitHub's
[private vulnerability reporting](https://github.com/mrkwjc/fempy/security/advisories/new)
or by email to mwojc@p.lodz.pl.

Please include a description of the issue, the steps or a script to
reproduce it, and the versions of fempy and JAX. You will get a reply
within a week; once the issue is confirmed, a fix is prepared and
released, and the issue is disclosed with credit to you unless you
prefer otherwise.

fempy runs the code it is given: scripts, material laws and functions
passed to it are executed with the user's permissions. Loading the
files fempy saves (`fempy.io.load`, `Analysis.load`, `Monitor.load`)
reads plain data, NumPy arrays and JSON, without unpickling: it does
not execute code from the file.
