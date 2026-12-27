//! Stdlib-only UTC `strftime_now(fmt)` helper for HuggingFace Jinja2 chat templates.

use std::fmt::Write;
use std::time::{SystemTime, UNIX_EPOCH};

const MONTH_FULL: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const MONTH_SHORT: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

const WEEKDAY_FULL: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

const WEEKDAY_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/// Format the current UTC wall-clock time using Python/C `strftime` directives.
pub(crate) fn strftime_now(fmt: &str) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0i64, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
    format_utc_timestamp(secs, fmt)
}

/// Howard Hinnant's proleptic Gregorian `civil_from_days` algorithm (UTC, zero external deps).
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + i64::from(m <= 2);
    (year, m, d)
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn day_of_year(year: i64, month: u32, day: u32) -> u32 {
    const CUM_DAYS: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let base = CUM_DAYS[(month.saturating_sub(1) as usize).min(11)];
    let leap = u32::from(month > 2 && is_leap_year(year));
    base + leap + day
}

/// Format an arbitrary Unix timestamp (seconds since 1970-01-01T00:00:00Z) in UTC.
pub(crate) fn format_utc_timestamp(unix_secs: i64, fmt: &str) -> String {
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400) as u32;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    // 1970-01-01 was Thursday (4).
    let wday = (days + 4).rem_euclid(7) as usize;
    let iso_wday = if wday == 0 { 7 } else { wday };
    let month_idx = (month.saturating_sub(1) as usize).min(11);
    let hour12 = match hour % 12 {
        0 => 12,
        h => h,
    };
    let am_pm = if hour < 12 { "AM" } else { "PM" };
    let doy = day_of_year(year, month, day);

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let no_pad = matches!(chars.peek(), Some('-'));
        if no_pad {
            chars.next();
        }
        let Some(spec) = chars.next() else {
            out.push('%');
            if no_pad {
                out.push('-');
            }
            break;
        };
        match spec {
            '%' => out.push('%'),
            'Y' => {
                let _ = write!(out, "{year:04}");
            }
            'y' => {
                let _ = write!(out, "{:02}", year.rem_euclid(100));
            }
            'm' => {
                if no_pad {
                    let _ = write!(out, "{month}");
                } else {
                    let _ = write!(out, "{month:02}");
                }
            }
            'd' => {
                if no_pad {
                    let _ = write!(out, "{day}");
                } else {
                    let _ = write!(out, "{day:02}");
                }
            }
            'e' => {
                let _ = write!(out, "{day:2}");
            }
            'H' => {
                if no_pad {
                    let _ = write!(out, "{hour}");
                } else {
                    let _ = write!(out, "{hour:02}");
                }
            }
            'I' => {
                if no_pad {
                    let _ = write!(out, "{hour12}");
                } else {
                    let _ = write!(out, "{hour12:02}");
                }
            }
            'M' => {
                if no_pad {
                    let _ = write!(out, "{minute}");
                } else {
                    let _ = write!(out, "{minute:02}");
                }
            }
            'S' => {
                if no_pad {
                    let _ = write!(out, "{second}");
                } else {
                    let _ = write!(out, "{second:02}");
                }
            }
            'p' => out.push_str(am_pm),
            'B' => out.push_str(MONTH_FULL[month_idx]),
            'b' | 'h' => out.push_str(MONTH_SHORT[month_idx]),
            'A' => out.push_str(WEEKDAY_FULL[wday]),
            'a' => out.push_str(WEEKDAY_SHORT[wday]),
            'F' => {
                let _ = write!(out, "{year:04}-{month:02}-{day:02}");
            }
            'T' => {
                let _ = write!(out, "{hour:02}:{minute:02}:{second:02}");
            }
            'j' => {
                let _ = write!(out, "{doy:03}");
            }
            'w' => {
                let _ = write!(out, "{wday}");
            }
            'u' => {
                let _ = write!(out, "{iso_wday}");
            }
            'Z' => out.push_str("UTC"),
            'z' => out.push_str("+0000"),
            other => {
                out.push('%');
                if no_pad {
                    out.push('-');
                }
                out.push(other);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_known_utc_timestamps_and_leap_day() {
        // 1970-01-01 00:00:00 UTC (Thursday)
        assert_eq!(
            format_utc_timestamp(0, "%Y-%m-%d %H:%M:%S %A %B %Z %z %%"),
            "1970-01-01 00:00:00 Thursday January UTC +0000 %"
        );
        // 2024-02-29 15:04:05 UTC (leap day Thursday, day 60 of year)
        let leap_ts = 1_709_219_045;
        assert_eq!(
            format_utc_timestamp(leap_ts, "%F %T | %d %b %Y | %-d %-m %-I %p | %a %j %w %u"),
            "2024-02-29 15:04:05 | 29 Feb 2024 | 29 2 3 PM | Thu 060 4 4"
        );
    }

    #[test]
    fn strftime_now_produces_valid_iso_date() {
        let rendered = strftime_now("%Y-%m-%d");
        assert_eq!(rendered.len(), 10);
        assert_eq!(&rendered[4..5], "-");
        assert_eq!(&rendered[7..8], "-");
        let year: u32 = rendered[0..4].parse().expect("numeric year");
        assert!(year >= 2024);
    }
}
