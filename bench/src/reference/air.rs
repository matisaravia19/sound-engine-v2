//! Atmospheric absorption of ISO 9613-1, the closed form the engine's
//! tabulated attenuation (`AIR_ATTENUATION_DB_PER_KM`) was taken from.

/// Pure-tone attenuation in decibels per meter at `frequency_hz`, for air at
/// `celsius` degrees, `humidity` percent relative humidity and `kilopascals`
/// of pressure: oxygen and nitrogen relaxation plus classical absorption.
pub fn attenuation_db_per_meter(
    frequency_hz: f64,
    celsius: f64,
    humidity: f64,
    kilopascals: f64,
) -> f64 {
    const REFERENCE_PRESSURE: f64 = 101.325;
    const REFERENCE_TEMPERATURE: f64 = 293.15;
    const TRIPLE_POINT: f64 = 273.16;
    let pressure = kilopascals / REFERENCE_PRESSURE;
    let kelvin = celsius + 273.15;
    let temperature = kelvin / REFERENCE_TEMPERATURE;
    // Molar concentration of water vapour, in percent.
    let saturation = 10_f64.powf(-6.8346 * (TRIPLE_POINT / kelvin).powf(1.261) + 4.6151);
    let vapour = humidity * saturation / pressure;
    let oxygen = pressure * (24.0 + 4.04e4 * vapour * (0.02 + vapour) / (0.391 + vapour));
    let nitrogen = pressure
        * temperature.powf(-0.5)
        * (9.0 + 280.0 * vapour * (-4.170 * (temperature.powf(-1.0 / 3.0) - 1.0)).exp());
    let f2 = frequency_hz * frequency_hz;
    8.686
        * f2
        * (1.84e-11 / pressure * temperature.sqrt()
            + temperature.powf(-2.5)
                * (0.01275 * (-2239.1 / kelvin).exp() / (oxygen + f2 / oxygen)
                    + 0.1068 * (-3352.0 / kelvin).exp() / (nitrogen + f2 / nitrogen)))
}

/// [`attenuation_db_per_meter`] for the air the engine tabulates: 20
/// degrees Celsius, 50% relative humidity, one standard atmosphere.
pub fn standard_db_per_meter(frequency_hz: f64) -> f64 {
    attenuation_db_per_meter(frequency_hz, 20.0, 50.0, 101.325)
}

#[cfg(test)]
#[path = "../../tests/unit/reference/air.rs"]
mod tests;
