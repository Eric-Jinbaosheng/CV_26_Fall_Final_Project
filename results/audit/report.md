# Data quality and five-image comparisons

The official lists contain 7,197 night queries. The original pose matcher found 2,860 twins. The shared-gallery rule retains 2,596 pairs across five sites and 56 night recordings. The 2,553 distinct eligible daytime sources imply 43 extra uses of a source. Pooled median translation is 0.419 m and median viewing-axis offset is 4.96 degrees. Pose percentiles refer to eligible pairs.

The original matcher minimizes distance in metres plus viewing-axis angle divided by ten among daytime frames within 1 m and under 10 degrees, excluding official gallery frames. B2 excludes the twin's entire daytime recording and any byte-identical source copies from every variant's gallery. Both actual query poses must retain a positive within 5 m and 30 degrees. Among matched queries, 227 lost positives for both poses, 20 for the real pose alone and 17 for the twin alone.

We checked one file per distinct matched source and generator, including pairs excluded later. CycleGAN has 2,814/2,814 readable RGB images and InstructPix2Pix has 2,814/2,814. See generated_image_audit.csv for missing files, decoding errors and image dimensions. These figures describe saved outputs. Historical generation attempts, retries and visual realism cannot be inferred from file readability.

Each of the five B5 representative pair IDs has one panel per generator, for ten panels. Day, real night, clean synthetic, medium noise and medium blur appear in that order. All five views rotate 90 degrees clockwise for display. The last two columns use the exact medium-strength image transforms used by the retrieval sweep. Selection and source paths are in panel_manifest.csv. The earlier outcome-based selection covers five sites and need not reflect typical visual quality.

## Generation records

The original query-generation logs cover all five sites. CycleGAN queued 2,814 of 2,814 sources. InstructPix2Pix queued 2,807 of 2,814, with seven Bodleian files already present. The generation script skips existing outputs. Neither query-generation log contains a Python traceback. File readability and the logged queue are independently checked in generated_image_audit.csv and generation_coverage.csv. The logs do not give complete attempt or retry histories.
