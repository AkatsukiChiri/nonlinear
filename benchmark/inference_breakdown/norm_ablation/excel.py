"""Write formatted Excel sheets without additional Python dependencies."""

from pathlib import Path
import xml.etree.ElementTree as ET

def write_excel(sheets: dict[str, list[list]], destination: Path) -> None:
    """Write numeric and text cells as a standard Office Open XML workbook."""
    from zipfile import ZIP_DEFLATED, ZipFile

    spreadsheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relationships = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    content = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("", spreadsheet)
    ET.register_namespace("r", relationships)

    def tag(name: str) -> str:
        return f"{{{spreadsheet}}}{name}"

    def column_name(number: int) -> str:
        name = ""
        while number:
            number, remainder = divmod(number - 1, 26)
            name = chr(65 + remainder) + name
        return name

    def relationship(kind: str, target: str, identifier: int) -> ET.Element:
        return ET.Element(f"{{{package}}}Relationship", {
            "Id": f"rId{identifier}", "Type": f"{relationships}/{kind}", "Target": target,
        })

    def serialize(element: ET.Element) -> bytes:
        return ET.tostring(element, encoding="utf-8", xml_declaration=True)

    workbook = ET.Element(tag("workbook"))
    sheet_list = ET.SubElement(workbook, tag("sheets"))
    workbook_rels = ET.Element(f"{{{package}}}Relationships")
    root_rels = ET.Element(f"{{{package}}}Relationships")
    root_rels.append(relationship("officeDocument", "xl/workbook.xml", 1))
    types = ET.Element(f"{{{content}}}Types")
    for extension, mime in (("rels", "application/vnd.openxmlformats-package.relationships+xml"),
                            ("xml", "application/xml")):
        ET.SubElement(types, f"{{{content}}}Default", {"Extension": extension, "ContentType": mime})

    def override(path: str, kind: str) -> None:
        ET.SubElement(types, f"{{{content}}}Override", {
            "PartName": path,
            "ContentType": f"application/vnd.openxmlformats-officedocument.spreadsheetml.{kind}+xml",
        })

    override("/xl/workbook.xml", "sheet.main")
    override("/xl/styles.xml", "styles")
    workbook_rels.append(relationship("styles", "styles.xml", len(sheets) + 1))
    styles = f"""<styleSheet xmlns="{spreadsheet}">
      <fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>
       <font><b/><sz val="11"/><name val="Calibri"/></font></fonts>
      <fills count="3"><fill><patternFill patternType="none"/></fill>
       <fill><patternFill patternType="gray125"/></fill>
       <fill><patternFill patternType="solid"><fgColor rgb="FFD9E7F0"/><bgColor indexed="64"/></patternFill></fill></fills>
      <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
      <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
      <cellXfs count="4"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
       <xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>
       <xf numFmtId="10" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
       <xf numFmtId="2" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs>
      <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
      </styleSheet>"""
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for identifier, (name, rows) in enumerate(sheets.items(), start=1):
            relative = f"worksheets/sheet{identifier}.xml"
            override(f"/xl/{relative}", "worksheet")
            workbook_rels.append(relationship("worksheet", relative, identifier))
            ET.SubElement(sheet_list, tag("sheet"), {
                "name": name, "sheetId": str(identifier), f"{{{relationships}}}id": f"rId{identifier}",
            })
            sheet = ET.Element(tag("worksheet"))
            view = ET.SubElement(ET.SubElement(sheet, tag("sheetViews")), tag("sheetView"),
                                 {"workbookViewId": "0"})
            ET.SubElement(view, tag("pane"), {"ySplit": "1", "topLeftCell": "A2",
                                             "activePane": "bottomLeft", "state": "frozen"})
            columns = ET.SubElement(sheet, tag("cols"))
            for col, header in enumerate(rows[0], start=1):
                width = 110 if header == "Notes" else (
                    34 if header == "Execution path" else max(16, len(header) + 2)
                )
                ET.SubElement(columns, tag("col"), {"min": str(col), "max": str(col),
                                                    "width": str(width), "customWidth": "1"})
            sheet_data = ET.SubElement(sheet, tag("sheetData"))
            for row_number, row in enumerate(rows, start=1):
                row_element = ET.SubElement(sheet_data, tag("row"), {"r": str(row_number)})
                for col, value in enumerate(row, start=1):
                    attrs = {"r": f"{column_name(col)}{row_number}"}
                    numeric = row_number > 1 and isinstance(value, (int, float))
                    if numeric:
                        attrs["s"] = ("2" if "share" in rows[0][col - 1].lower() else
                                      "3" if isinstance(value, float) else "0")
                        cell = ET.SubElement(row_element, tag("c"), attrs)
                        ET.SubElement(cell, tag("v")).text = str(value)
                    else:
                        attrs["t"] = "inlineStr"
                        if row_number == 1:
                            attrs["s"] = "1"
                        cell = ET.SubElement(row_element, tag("c"), attrs)
                        inline = ET.SubElement(cell, tag("is"))
                        ET.SubElement(inline, tag("t")).text = str(value)[:32767]
            ET.SubElement(sheet, tag("autoFilter"), {
                "ref": f"A1:{column_name(len(rows[0]))}{len(rows)}",
            })
            archive.writestr(f"xl/{relative}", serialize(sheet))
        archive.writestr("xl/workbook.xml", serialize(workbook))
        archive.writestr("xl/styles.xml", styles)
        archive.writestr("xl/_rels/workbook.xml.rels", serialize(workbook_rels))
        archive.writestr("_rels/.rels", serialize(root_rels))
        archive.writestr("[Content_Types].xml", serialize(types))

