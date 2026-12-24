# Data dropout

## Symptoms
Readings are missing, frozen at one value or fall to zero.

## Possible causes
Network outage, logger crash, sensor power loss.

## Checks
1. Check the timestamps for gaps.
2. Check the logger and network.
3. Check sensor power.

## Action
Restore the data link and mark the affected period as unreliable.
