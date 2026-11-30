# Confirmation harness restart

The first confirmation attempt stopped on its second process, before the candidate kernel launched. The shell helper used global `cap` and `entry` variables. Running the reference changed the selected cap from 4 to 16, and the candidate cache guard correctly rejected loading a cap-4 library with cap 16 requested.

The fix declares per-case settings and command arrays local to `run_case`. It changes the launch script only. The same fix was applied to cohort 30 before any of its GPU runs.

The interrupted pair is excluded in full. Its files and failure reason are retained in the remote `failed-confirmation-attempt/` directory. All six confirmation pairs restart using the already selected candidate and unchanged compiled libraries. Screening data remain valid. `executed-driver.sh` identifies the initial screen/launch attempt; `confirmation-driver.sh` is the actual restarted confirmation and profiling driver. The initial coordinator stopped before cohort 30; the resumed command runs the confirmation driver and then cohort 30 sequentially in allocation 61925930.
