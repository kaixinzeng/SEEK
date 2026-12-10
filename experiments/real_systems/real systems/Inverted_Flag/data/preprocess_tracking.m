function [train_data, comparison] = preprocess_tracking(output_file, source_dir)
%PREPROCESS_TRACKING Rebuild the single-record Flag MAT from tracking.csv.
% With no arguments, rebuild and compare in memory; no files are written.
% To save, provide a NEW MAT filename: preprocess_tracking('new/path/data.mat').
% The existing raw/preprocessed_data.mat is never replaced.
%
% Processing follows flag_preprocess.m distributed with Yang et al.,
% "Modeling nonlinear dynamics from videos", DOI 10.1007/s11071-024-10687-8.
% This entry processes only the bundled trajectory and retains its original
% filters, crop, and coordinate scaling. It does not run video tracking.

    here = fileparts(mfilename('fullpath'));
    if nargin < 1
        output_file = '';
    end
    if nargin < 2
        source_dir = fullfile(here, 'raw', 'flag_tracking');
    end
    output_file = char(output_file);
    if ~isempty(output_file) && (isfile(output_file) || isfolder(output_file))
        error('Flag:OutputExists', 'Refusing to replace existing path: %s', output_file);
    end

    input_file = fullfile(source_dir, 'tracking.csv');
    data = readtable(input_file);
    time = data.time';
    position = [data.center_x'; -data.center_y'];
    if any(~isfinite([time, position(:)'])) || any(diff(time) <= 0)
        error('Flag:InvalidInput', 'Invalid tracking data: %s', input_file);
    end
    position = smoothdata(position, 2, 'sgolay', 40);
    middle = 5:size(position, 2)-4;
    dt = time(middle + 1) - time(middle);
    velocity = (4/5 * (position(:,middle+1) - position(:,middle-1)) ...
        - 1/5 * (position(:,middle+2) - position(:,middle-2)) ...
        + 4/105 * (position(:,middle+3) - position(:,middle-3)) ...
        - 1/280 * (position(:,middle+4) - position(:,middle-4))) ./ dt;
    acceleration = (8/5 * (position(:,middle+1) + position(:,middle-1)) ...
        - 1/5 * (position(:,middle+2) + position(:,middle-2)) ...
        + 8/315 * (position(:,middle+3) + position(:,middle-3)) ...
        - 1/560 * (position(:,middle+4) + position(:,middle-4)) ...
        - 205/72 * position(:,middle)) ./ dt.^2;
    velocity = smoothdata(velocity, 2, 'sgolay', 40);
    acceleration = smoothdata(acceleration, 2, 'sgolay', 40);

    first = 50;
    cut = 3000;
    position = position(:, first+4:end-4-cut);
    velocity = velocity(:, first:end-cut);
    acceleration = acceleration(:, first:end-cut);
    time = time(first+4:end-4-cut);
    [y_origin, origin_index] = min(position(2,:));
    x_origin = position(1,origin_index);

    train_data = struct();
    train_data.time_int = time - time(1);
    train_data.x = (position(1,:) - x_origin) / 349;
    train_data.y = (position(2,:) - y_origin) / 679;
    train_data.dx = velocity(1,:) / 349;
    train_data.dy = velocity(2,:) / 679;
    train_data.ddx = acceleration(1,:) / 349;
    train_data.ddy = acceleration(2,:) / 679;

    archived = load(fullfile(here, 'raw', 'preprocessed_data.mat'), 'train_data');
    if numel(archived.train_data) ~= 1
        error('Flag:RecordCount', 'Expected one bundled tracking record.');
    end
    fields = fieldnames(train_data);
    comparison = struct('source_csv', 'tracking.csv', ...
        'max_absolute_difference', 0, 'exact', true);
    for index = 1:numel(fields)
        field = fields{index};
        actual = train_data.(field);
        expected = archived.train_data.(field);
        if ~isequal(size(actual), size(expected)) || any(~isfinite(actual(:)))
            error('Flag:ShapeOrValues', 'Unexpected values in %s.', field);
        end
        delta = max(abs(actual(:) - expected(:)));
        comparison.max_absolute_difference = max( ...
            comparison.max_absolute_difference, delta);
        comparison.exact = comparison.exact && isequal(actual, expected);
    end
    fprintf('tracking.csv: max difference %.12g; exact=%d\n', ...
        comparison.max_absolute_difference, comparison.exact);
    if comparison.max_absolute_difference > 1e-10
        error('Flag:ComparisonFailed', 'Reconstruction differs from the archive; no MAT was saved.');
    end

    if ~isempty(output_file)
        parent = fileparts(output_file);
        if ~isempty(parent) && ~isfolder(parent)
            mkdir(parent);
        end
        save(output_file, 'train_data', '-v7');
        fprintf('Saved one record to %s\n', output_file);
    end
end
