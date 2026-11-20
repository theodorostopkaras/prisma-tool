// Dash DataTable drops an edit when a cell is cleared and the user then clicks
// another cell (only Enter / Tab kept it), so a typed FITS header value could not
// be deleted. Blurring the editing input before the click lands commits the edit.
document.addEventListener('mousedown', function (e) {
    var el = document.activeElement;
    if (el && el.classList.contains('dash-cell-value') && el.classList.contains('focused')
            && !el.contains(e.target)) {
        el.blur();
    }
}, true);
