/** Where a recorded number came from: the exact command, and the repo revision it ran at. */
export interface Receipt {
  value: string;
  command: string;
  revision: string;
  date: string;
}

/** Printed `ZERO_ALLOC_SCHEDULER_RECEIPT: plain=0 verify_replay=0 mtp=0 sampled=0`. */
export const heapAllocations: Receipt = {
  value: '0',
  command: 'cargo test --offline --locked -p rk-scheduler --test zero_alloc_scheduler -- --nocapture',
  revision: 'a6aa08e',
  date: '2026-12-26',
};

/** Printed `selftest: 11 gates, 0 problems, 0 skipped`. */
export const plantedFaults: Receipt = {
  value: '11/11',
  command: 'PYTHONPATH=testkit/src python3 -m recipe_testkit selftest',
  revision: 'a6aa08e',
  date: '2026-12-26',
};
