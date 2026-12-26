// Shared accessible switch control (`role="switch"`) for all pure boolean settings
// across ConfigSettings, OptionsDialog, and PdfExportCard (P5).

export function Switch({
  id,
  checked,
  disabled = false,
  ariaLabel,
  ariaLabelledBy,
  ariaDescribedBy,
  onChange,
}: {
  id?: string;
  checked: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  ariaLabelledBy?: string;
  ariaDescribedBy?: string;
  onChange: (checked: boolean) => void;
}) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      class={checked ? "switch is-on" : "switch"}
      aria-checked={checked}
      aria-label={ariaLabel}
      aria-labelledby={ariaLabelledBy}
      aria-describedby={ariaDescribedBy}
      disabled={disabled}
      onClick={() => {
        if (!disabled) onChange(!checked);
      }}
    />
  );
}
